"""Optional notification sender (Telegram Bot) for unattended CLI pipelines."""

from __future__ import annotations

import logging
from typing import Any

import requests

from src.ingestion.rate_limiter import get_env_var

logger = logging.getLogger(__name__)


def send_telegram_message(text: str, timeout_s: float = 10.0) -> bool:
    """Send a message via Telegram Bot API if TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID are set.

    Returns True if sent, False if unconfigured or failed (never raises).
    """
    token = get_env_var("TELEGRAM_BOT_TOKEN")
    chat_id = get_env_var("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        logger.info("Telegram not configured (TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID); skipping alert.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "text": text[:4000]},
            timeout=timeout_s,
        )
        resp.raise_for_status()
        logger.info("Telegram notification sent.")
        return True
    except Exception as exc:
        logger.warning("Failed to send Telegram notification: %s", exc)
        return False


def format_pipeline_summary(
    title: str,
    macro_regime: dict[str, Any],
    top_picks_by_horizon: dict[str, list[dict[str, Any]]],
) -> str:
    """Format a concise human-readable summary for Telegram/logs."""
    lines = [
        f"*{title}*",
        (
            f"Macro: {macro_regime.get('regime')} (score={macro_regime.get('regime_score')}) | "
            f"SPY={macro_regime.get('spy_price')} | VIX={macro_regime.get('vix_level')}"
        ),
    ]
    for horizon, rows in top_picks_by_horizon.items():
        top5 = ", ".join(f"{r['symbol']}({r['score']})" for r in rows[:5])
        lines.append(f"- {horizon}: {top5 or 'N/A'}")
    return "\n".join(lines)
