"""Generative AI explainability layer for Top-N stock selections.

Produces strict JSON qualitative thesis, catalysts, red flags, and conviction level
using quantitative metrics, latest Finnhub headlines from SQLite, and 10-K/10-Q
excerpts via edgartools, with SQLite caching and full fault tolerance.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import requests

from src.db.repository import (
    get_cached_explanation,
    get_recent_news,
    upsert_ai_explanation,
)
from src.db.schema import DEFAULT_CONFIG_PATH, get_connection, init_db, load_config
from src.ingestion.rate_limiter import RateLimiter, get_env_var, load_env_file
from src.models.scorer import run_scoring_pipeline

logger = logging.getLogger(__name__)

VALID_CONVICTIONS = ("ALTO", "MEDIO", "PRECAUCION")


def _extract_sec_excerpts(symbol: str, max_chars: int = 1200) -> dict[str, str]:
    """Best-effort extraction of Risk Factors and MD&A from latest 10-K/10-Q via edgartools."""
    sec_identity = get_env_var("SEC_USER_AGENT")
    if not sec_identity:
        return {}

    try:
        from edgar import Company, set_identity

        set_identity(sec_identity)
        filings = Company(symbol.replace("-", ".")).get_filings(form=["10-K", "10-Q"])
        if filings is None or len(filings) == 0:
            return {}
        latest = filings.latest(1)
        obj = latest.obj() if latest is not None else None
        if obj is None:
            return {}

        excerpts: dict[str, str] = {}
        for attr_name, label in (("risk_factors", "riesgos"), ("management_discussion", "mda")):
            val = getattr(obj, attr_name, None)
            if val:
                text = " ".join(str(val).split())[:max_chars]
                if text:
                    excerpts[label] = text
        return excerpts
    except Exception as exc:
        logger.debug("SEC excerpt fetch skipped for %s: %s", symbol, exc)
        return {}


def _build_prompt(
    symbol: str,
    horizon: str,
    metrics: dict[str, Any],
    headlines: list[dict[str, Any]],
    sec_excerpts: dict[str, str],
) -> str:
    news_lines = [
        f"- [{n.get('published_at', '')[:10]}] {n.get('headline', '')}"
        for n in headlines[:10]
    ]
    news_block = "\n".join(news_lines) if news_lines else "- Sin titulares recientes en caché."

    sec_block = ""
    if sec_excerpts:
        if "riesgos" in sec_excerpts:
            sec_block += f"\nExtracto Riesgos (10-K/10-Q): {sec_excerpts['riesgos']}\n"
        if "mda" in sec_excerpts:
            sec_block += f"\nExtracto Gerencial (MD&A): {sec_excerpts['mda']}\n"
    else:
        sec_block = "\nExtractos 10-K/10-Q: No disponibles en esta consulta.\n"

    compact_metrics = {
        k: v
        for k, v in metrics.items()
        if k not in ("rationale",) and v is not None
    }

    return (
        "Eres un analista financiero institucional. Analiza la siguiente acción seleccionada "
        f"para el horizonte '{horizon}' y responde EXCLUSIVAMENTE con un objeto JSON válido "
        "(sin markdown, sin texto adicional) con exactamente estas 4 claves:\n"
        '1. "resumen_tesis": string (1 frase corta y clara en español para mostrar en tabla).\n'
        '2. "catalizadores": array de 2 a 3 strings concretos en español.\n'
        '3. "banderas_rojas": array de 1 a 3 strings sobre riesgos legales, regulatorios, deuda, geopolítica o dependencia de clientes.\n'
        '4. "nivel_conviccion_cualitativa": exactamente uno de "ALTO", "MEDIO" o "PRECAUCION".\n\n'
        f"Ticker: {symbol}\n"
        f"Métricas cuantitativas: {json.dumps(compact_metrics, ensure_ascii=False)}\n"
        f"Últimos titulares:\n{news_block}\n"
        f"{sec_block}"
    )


def _validate_ai_payload(raw_text: str) -> dict[str, Any]:
    """Parse and strictly validate LLM JSON response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()

    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("LLM output is not a JSON object")

    resumen = str(data.get("resumen_tesis", "")).strip()
    catalizadores = [str(x).strip() for x in data.get("catalizadores", []) if str(x).strip()]
    banderas = [str(x).strip() for x in data.get("banderas_rojas", []) if str(x).strip()]
    conv = str(data.get("nivel_conviccion_cualitativa", "MEDIO")).strip().upper()

    if not resumen:
        raise ValueError("Missing resumen_tesis")
    if not catalizadores:
        raise ValueError("Missing catalizadores")
    if conv not in VALID_CONVICTIONS:
        conv = "MEDIO"

    return {
        "resumen_tesis": resumen,
        "catalizadores": catalizadores[:3],
        "banderas_rojas": banderas[:3] if banderas else ["Sin banderas rojas críticas detectadas en los titulares recientes."],
        "nivel_conviccion_cualitativa": conv,
    }


def _call_llm(prompt: str, api_key: str, timeout_s: float = 12.0) -> dict[str, Any]:
    """Call Gemini or OpenAI-compatible API and return validated JSON."""
    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()
    if not provider:
        if api_key.startswith("sk-"):
            provider = "openai"
        else:
            provider = "gemini"

    if provider == "gemini":
        model = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            f"?key={api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.2,
            },
        }
        resp = requests.post(url, json=payload, timeout=timeout_s)
        if not resp.ok:
            raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
        body = resp.json()
        text = body["candidates"][0]["content"]["parts"][0]["text"]
        return _validate_ai_payload(text)

    # OpenAI or OpenAI-compatible endpoint
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    resp = requests.post(
        f"{base_url}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        },
        timeout=timeout_s,
    )
    if not resp.ok:
        raise RuntimeError(f"OpenAI HTTP {resp.status_code}: {resp.text[:300]}")
    body = resp.json()
    text = body["choices"][0]["message"]["content"]
    return _validate_ai_payload(text)


def _fallback_explanation(
    symbol: str,
    horizon: str,
    metrics: dict[str, Any],
    headlines: list[dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    """Deterministic valid JSON fallback when LLM is unavailable or fails."""
    score = float(metrics.get("score", 0.0))
    conv = "ALTO" if score >= 75.0 else ("MEDIO" if score >= 55.0 else "PRECAUCION")
    rationale = metrics.get("rationale") or f"Puntaje cuantitativo {score:.1f}/100 en {horizon}."
    catalizadores = [
        f"Puntaje cuantitativo sólido ({score:.1f}/100) en horizonte {horizon}.",
        f"Cobertura informativa reciente: {len(headlines)} titulares analizados.",
    ]
    banderas = [
        f"Análisis cualitativo LLM no disponible ({reason}); validar noticias manualmente."
    ]
    if metrics.get("earnings_alert"):
        banderas.insert(0, f"Earnings próximos el {metrics.get('next_earnings_date')}.")

    return {
        "resumen_tesis": f"{symbol}: {rationale}",
        "catalizadores": catalizadores,
        "banderas_rojas": banderas,
        "nivel_conviccion_cualitativa": conv,
        "fallback": True,
    }


def explain_top_picks(
    conn: sqlite3.Connection,
    top_picks: list[dict[str, Any]],
    horizon: str,
    as_of_date: str | None = None,
    include_sec_excerpts: bool = True,
    max_workers: int = 5,
) -> list[dict[str, Any]]:
    """Enrich Top-N quantitative picks with cached or freshly generated LLM JSON explanations."""
    eff_date = as_of_date or date.today().isoformat()
    api_key = get_env_var("LLM_API_KEY")

    results_by_symbol: dict[str, dict[str, Any]] = {}
    pending_jobs: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    for pick in top_picks:
        sym = pick["symbol"]
        cached = get_cached_explanation(conn, sym, eff_date, horizon)
        if cached is not None:
            results_by_symbol[sym] = cached
            continue
        headlines = get_recent_news(conn, sym, limit=10, end_date=eff_date)
        pending_jobs.append((pick, headlines))

    if pending_jobs:
        if not api_key:
            for pick, headlines in pending_jobs:
                sym = pick["symbol"]
                results_by_symbol[sym] = {
                    "symbol": sym,
                    "as_of_date": eff_date,
                    "horizon": horizon,
                    "cached": False,
                    **_fallback_explanation(sym, horizon, pick, headlines, "LLM_API_KEY no configurada"),
                }
        else:
            llm_rpm = float(os.getenv("LLM_RPM", "12"))
            llm_limiter = RateLimiter(max(llm_rpm / 60.0, 0.05))

            def _worker(pick: dict[str, Any], headlines: list[dict[str, Any]]) -> tuple[str, dict[str, Any], bool]:
                sym = pick["symbol"]
                sec_excerpts = _extract_sec_excerpts(sym) if include_sec_excerpts else {}
                prompt = _build_prompt(sym, horizon, pick, headlines, sec_excerpts)
                for attempt in range(2):
                    llm_limiter.wait()
                    try:
                        parsed = _call_llm(prompt, api_key)
                        return sym, parsed, True
                    except Exception as exc:
                        if "429" in str(exc) and attempt == 0:
                            logger.info("LLM 429 rate limit for %s; waiting 12s before retry...", sym)
                            time.sleep(12.0)
                            continue
                        logger.warning("LLM call failed for %s: %s", sym, exc)
                        return sym, _fallback_explanation(sym, horizon, pick, headlines, "error de red/API"), False
                return sym, _fallback_explanation(sym, horizon, pick, headlines, "error de red/API"), False

            with ThreadPoolExecutor(max_workers=min(max_workers, 3)) as pool:
                futures = [pool.submit(_worker, pick, hl) for pick, hl in pending_jobs]
                for fut in as_completed(futures):
                    sym, parsed, should_cache = fut.result()
                    now_iso = datetime.now(timezone.utc).isoformat()
                    record = {
                        "symbol": sym,
                        "as_of_date": eff_date,
                        "horizon": horizon,
                        "resumen_tesis": parsed["resumen_tesis"],
                        "catalizadores": parsed["catalizadores"],
                        "banderas_rojas": parsed["banderas_rojas"],
                        "nivel_conviccion_cualitativa": parsed["nivel_conviccion_cualitativa"],
                        "raw_json": json.dumps(parsed, ensure_ascii=False),
                        "created_at": now_iso,
                        "cached": False,
                        "fallback": parsed.get("fallback", False),
                    }
                    if should_cache:
                        upsert_ai_explanation(conn, record)
                    results_by_symbol[sym] = record

    return [results_by_symbol[p["symbol"]] for p in top_picks]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate AI explanations for Top-N picks.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument(
        "--horizon",
        default="medium_term",
        choices=("short_term", "medium_term", "long_term"),
    )
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--as-of-date", default=None)
    parser.add_argument("--no-sec", action="store_true", help="Skip live SEC 10-K/10-Q excerpt fetch.")
    args = parser.parse_args(argv)

    load_env_file()
    config = load_config(args.config)
    db_path = init_db(config["database"]["path"])

    t0 = time.monotonic()
    with get_connection(db_path) as conn:
        scoring = run_scoring_pipeline(
            conn, config, as_of_date=args.as_of_date, top_n=args.top_n
        )
        picks = scoring[args.horizon]
        explanations = explain_top_picks(
            conn,
            picks,
            horizon=args.horizon,
            as_of_date=args.as_of_date,
            include_sec_excerpts=not args.no_sec,
        )

    elapsed = time.monotonic() - t0
    print(json.dumps({"elapsed_seconds": round(elapsed, 2), "horizon": args.horizon, "results": explanations}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
