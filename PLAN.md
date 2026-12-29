# Plan de Desarrollo: Plataforma Personal de Análisis y Selección de Acciones

## 1. Objetivo del Sistema
Construir una aplicación modular en Python que oriente decisiones de inversión en el mercado de EE. UU. (universo inicial: S&P 500 / Nasdaq 100) combinando datos de mercado, fundamentales oficiales, contexto macroeconómico y análisis cualitativo asistido por IA.

El sistema **no predice precios exactos**: calcula probabilidades relativas, genera un ranking multifactorial separado por horizonte (corto, mediano y largo plazo), valida estrategias mediante backtesting riguroso contra el S&P 500 (`SPY`/`VOO`) y mantiene un registro inmutable de todas las señales generadas (ganadoras y perdedoras).

---

## 2. Stack Tecnológico (Costo Inicial $0)
* **Entorno:** docker
* **Lenguaje:** Python 3.11+
* **Datos de precios (OHLCV):** Tiingo API (principal) + `yfinance` (respaldo).
* **Fundamentales y reportes SEC:** SEC EDGAR mediante librería `edgartools`.
* **Datos macroeconómicos:** FRED API (`fredapi`).
* **Noticias y calendario de earnings:** Finnhub API (Free tier).
* **Almacenamiento local (Caché):** SQLite (`sqlite3` / `SQLAlchemy`) + Parquet para series largas de backtesting.
* **Análisis y ML:** `pandas`, `numpy`, `ta` (o `pandas-ta`), `scikit-learn`, `lightgbm`.
* **Capa de Explicabilidad IA:** API de LLM (configurable vía `.env`) aplicada únicamente al Top N finalista.
* **Interfaz Web:** Streamlit + Plotly.
* **Automatización:** Scripts CLI ejecutables vía `cron` o Task Scheduler.

---

## 3. Estructura del Proyecto
```text
stock-advisor/
├── PLAN.md
├── .env.example
├── .gitignore
├── requirements.txt
├── config/
│   └── settings.yaml          # Parámetros de pesos, umbrales, universo de tickers
├── data/
│   ├── market_data.db         # Base de datos SQLite (caché local)
│   └── raw/                   # Respaldos temporales o Parquet
├── src/
│   ├── db/
│   │   ├── schema.py          # Creación de tablas SQLite
│   │   └── repository.py      # Consultas y escrituras incrementales (UPSERT)
│   ├── ingestion/
│   │   ├── universe.py        # Lista de tickers (S&P 500 / Nasdaq 100)
│   │   ├── prices.py          # Descarga incremental OHLCV (Tiingo / yfinance)
│   │   ├── fundamentals.py    # SEC EDGAR con edgartools (10-K, 10-Q, Form 4)
│   │   ├── macro.py           # Series FRED (tasas, CPI, curva 10Y-2Y, VIX)
│   │   └── news.py            # Noticias y fechas de earnings (Finnhub)
│   ├── models/
│   │   ├── macro_regime.py    # Semáforo de régimen de mercado (Risk-On / Neutral / Risk-Off)
│   │   ├── short_term.py      # Filtros técnicos de timing, rupturas y volatilidad
│   │   ├── medium_term.py     # Ranking de momentum y modelo tabular (LightGBM)
│   │   ├── long_term.py       # Scoring fundamental (Calidad + Crecimiento + Valoración)
│   │   └── scorer.py          # Consolidador de puntajes y señales finales
│   ├── backtest/
│   │   ├── engine.py          # Simulador mensual/semanal con costos y deslizamiento
│   │   └── metrics.py         # CAGR, Max Drawdown, Sharpe, Sortino, Alpha vs SPY
│   ├── ai_analyst/
│   │   └── explainer.py       # Resumen "Por qué fue seleccionada" y banderas rojas
│   └── alerts/
│       └── notifier.py        # Alertas por Telegram o correo (opcional)
├── app/
│   └── dashboard.py           # Interfaz Streamlit multipágina
├── scripts/
│   ├── run_daily_update.py    # Pipeline diario (precios + señales corto plazo)
│   └── run_monthly_rebalance.py # Pipeline mensual (fundamentales + ranking + registro)
└── tests/                     # Pruebas unitarias (validación anti-sesgos y cálculos)


## 4. Principios de Ingeniería y Control de Sesgos
El desarrollo debe respetar estas reglas en todo el código:

Caché obligatorio: Ningún módulo de análisis, backtest o dashboard consulta APIs externas directamente; siempre leen desde SQLite/Parquet.

Sin sesgo de anticipación (Look-Ahead Bias): Los estados financieros solo son visibles para el modelo a partir de su filing_date (fecha de publicación oficial en la SEC), nunca en la fecha de cierre fiscal.

Transparencia histórica: Toda señal emitida se guarda en la tabla signals_log con fecha, precio de entrada, horizonte y motivo. No se borran señales perdedoras.

Respeto a límites de API: Implementar rate limiting (pausas y reintentos con backoff) en todos los conectores (ej. máx. 10 req/s en SEC EDGAR, 60 req/min en Finnhub).



##  5. Fases de Desarrollo
Fase 0: Inicialización, Configuración y Base de Datos
Objetivo: Dejar listo el esqueleto del proyecto, variables de entorno y esquema SQLite.

Tareas:

Crear estructura de carpetas, requirements.txt, .gitignore (excluyendo .env y data/*.db) y .env.example con claves: TIINGO_API_KEY, FRED_API_KEY, FINNHUB_API_KEY, SEC_USER_AGENT, LLM_API_KEY.

Crear config/settings.yaml con el universo inicial (ej. top 50 tickers líquidos para pruebas rápidas, escalable a S&P 500) y parámetros por defecto.

Implementar src/db/schema.py con las tablas base en SQLite:

tickers (symbol, name, sector, industry, active)

daily_prices (symbol, date, open, high, low, close, adj_close, volume)

fundamentals (symbol, filing_date, period_end, revenue, net_income, fcf, total_debt, cash, ebitda, roe, roic, pe_ratio)

macro_series (series_id, date, value)

news_events (symbol, published_at, headline, summary, source, url)

signals_log (id, created_at, symbol, horizon, score, regime, entry_price, exit_date, exit_price, return_pct, rationale)

Criterio de aceptación: Ejecutar un script de inicialización crea data/market_data.db con todas las tablas e índices ((symbol, date)) sin errores y carga un archivo de configuración válido.



Fase 1: Pipeline de Ingesta Incremental de Datos
Objetivo: Poblar la base de datos local de forma confiable y reanudable sin agotar cuotas gratuitas.

Tareas:

Implementar src/ingestion/universe.py para obtener los componentes del S&P 500 y Nasdaq 100, guardándolos en tickers.

Implementar src/ingestion/prices.py con descarga incremental (consulta la última fecha en SQLite por ticker y descarga solo días faltantes). Usar Tiingo como fuente primaria y yfinance como respaldo automático. Incluir siempre el benchmark SPY y el ETF de volatilidad/índices necesarios.

Implementar src/ingestion/macro.py usando fredapi para descargar al menos:

Tasa de fondos federales (FEDFUNDS)

Diferencial de curva 10Y-2Y (T10Y2Y)

Inflación (CPIAUCSL)

Spread de crédito High Yield (BAMLH0A0HYM2)

Índice VIX (VIXCLS)

Implementar src/ingestion/fundamentals.py usando edgartools (con set_identity desde .env) para extraer estados financieros históricos respetando filing_date.

Implementar src/ingestion/news.py con Finnhub para descargar titulares recientes y próximas fechas de earnings únicamente para una lista de tickers solicitados.

Criterio de aceptación: Correr scripts/run_daily_update.py sobre un subconjunto de prueba de 20 acciones + SPY llena las tablas locales; una segunda ejecución inmediata realiza 0 descargas duplicadas.




Fase 2: Motores de Análisis por Horizonte y Régimen Macro
Objetivo: Transformar los datos crudos en puntajes objetivos, reproducibles y separados por horizonte temporal.

Tareas:

Régimen de Mercado (macro_regime.py): Clasificar el entorno actual en RISK_ON, NEUTRAL o RISK_OFF combinando tendencia del S&P 500 (precio vs. SMA 200), nivel de VIX y pendiente de la curva/spreads de crédito.

Corto Plazo (short_term.py - Días a semanas): Calcular SMA 20/50/200, RSI(14), ATR(14), relación de volumen actual vs. promedio de 20 días y distancia a máximos de 52 semanas. Detectar consolidaciones/rupturas con confirmación de volumen y marcar alerta si hay earnings en los próximos 7 días.

Mediano Plazo (medium_term.py - 1 a 6 meses): Calcular Fuerza Relativa (RS) frente a SPY en ventanas de 1M, 3M y 6M, consistencia de tendencia y volatilidad ajustada. En una segunda iteración dentro de esta fase, añadir un modelo tabular LightGBM entrenado con ranking cross-sectional (percentil de retorno futuro a 1–3 meses).

Largo Plazo (long_term.py - 1 a 5+ años): Construir un puntaje compuesto de 0 a 100 ponderado por:

Calidad (40%): ROIC, margen operativo, generación de Free Cash Flow positivo.

Crecimiento (30%): Crecimiento anualizado (CAGR 3 años) de ingresos y FCF.

Salud financiera y valoración (30%): Deuda Neta/EBITDA y múltiplo EV/FCF o P/E relativo a su sector.

Consolidador (scorer.py): Generar el ranking diario/mensual por horizonte y guardar las entradas/salidas en signals_log.

Criterio de aceptación: Ejecutar el motor en consola imprime el régimen macro actual y el Top 10 de acciones para cada horizonte con sus métricas desglosadas y sin valores NaN no controlados.



Fase 3: Motor de Backtesting y Validación Histórica
Objetivo: Comprobar con datos históricos si el sistema supera o iguala al mercado ajustado por riesgo antes de usarlo con dinero real.

Tareas:

Implementar src/backtest/engine.py simulando un portafolio equiponderado del Top N (ej. Top 10 o Top 15) con rebalanceo mensual durante los últimos 5–10 años.

Incorporar costos de fricción configurables (deslizamiento/spread del 0.10% por operación) y reglas de protección según macro_regime.py (ej. pasar parcialmente a efectivo cuando el régimen es RISK_OFF).

Implementar validación Walk-Forward para el modelo de mediano plazo (entrenar en ventana histórica móvil y evaluar exclusivamente en periodos futuros no vistos).

Implementar src/backtest/metrics.py calculando y comparando contra SPY: Retorno total, CAGR, Volatilidad anualizada, Max Drawdown, Ratio de Sharpe, Tasa de acierto (Win Rate) y rotación anual (Turnover).

Escribir pruebas unitarias en tests/ verificando que ningún cálculo acceda a fechas futuras (date > as_of_date).

Criterio de aceptación: El motor genera una serie temporal de rendimiento acumulado (estrategia vs. SPY), tabla de métricas y lista histórica de operaciones simuladas exportable a CSV/JSON.



Fase 4: Capa de Explicabilidad con IA Generativa
Objetivo: Enriquecer únicamente el Top N seleccionado con análisis cualitativo legible (similar al resumen de "Por qué fue seleccionada" y detección de riesgos).

Tareas:

Implementar src/ai_analyst/explainer.py que reciba, para cada acción del Top 10:

Sus métricas numéricas y puntajes por horizonte.

Los últimos 10 titulares de Finnhub.

Extractos clave (sección de riesgos y resumen gerencial) del último 10-K/10-Q vía edgartools.

Construir un prompt estructurado con salida en JSON estricto que devuelva:

resumen_tesis (1 frase corta para la tabla principal).

catalizadores (2–3 puntos concretos).

banderas_rojas (riesgos legales, regulatorios, deuda, geopolítica o dependencia de clientes).

nivel_conviccion_cualitativa (ALTO, MEDIO, PRECAUCION).

Guardar el resultado cacheado en SQLite para no repetir llamadas al LLM sobre la misma fecha/ticker.

Criterio de aceptación: El módulo procesa el Top 10 en menos de 60 segundos con salida JSON válida, tolerando fallos de red sin romper el pipeline cuantitativo.



Fase 5: Dashboard Interactivo, Paper Trading y Automatización
Objetivo: Disponer de una interfaz visual clara para operar en simulación (paper trading) y monitorear el rendimiento real de las señales.

Tareas:

Crear app/dashboard.py en Streamlit con 4 vistas principales:

Resumen de Mercado: Semáforo de régimen macro (VIX, tasas, tendencia S&P 500) y alertas de earnings próximos.

Selecciones Actuales (Top Picks): Selector de horizonte (Corto / Mediano / Largo), tabla interactiva con puntaje, métricas clave y la columna "Por qué fue seleccionada" + panel desplegable de banderas rojas.

Backtest vs. Benchmark: Gráfica interactiva Plotly comparando la curva de la estrategia contra SPY (1A, 5A, Máx.) y tabla de métricas de riesgo.

Historial de Señales (Paper Trading): Registro completo de selecciones anteriores (fecha de entrada, fecha de salida, retorno real) mostrando tanto ganadoras como perdedoras para auditoría honesta.

Configurar scripts automatizados (run_daily_update.py y run_monthly_rebalance.py) con logs limpios y envío opcional de resumen vía bot de Telegram (src/alerts/notifier.py).

Criterio de aceptación: streamlit run app/dashboard.py carga en menos de 3 segundos leyendo únicamente desde SQLite, muestra todas las vistas funcionales y los scripts CLI corren de forma desatendida sin intervención manual.