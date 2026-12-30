DOCKER_COMPOSE ?= sudo docker compose
LIMIT ?= 30
TOP_N ?= 10
HORIZON ?= medium_term
SYMBOLS ?= AAPL GOOGL MSFT MA AMZN

.DEFAULT_GOAL := help

.PHONY: help build dashboard dashboard-restart dashboard-logs stop \
        init-db daily monthly propicks propicks-refresh valuation \
        13f ai backtest test shell

help: ## Muestra todos los comandos disponibles
	@echo "Financial Juice — Comandos Docker (usa 'make <comando>'):"
	@echo ""
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Variables opcionales: LIMIT=$(LIMIT) TOP_N=$(TOP_N) HORIZON=$(HORIZON) DOCKER_COMPOSE=\"$(DOCKER_COMPOSE)\""

build: ## Construir la imagen Docker
	$(DOCKER_COMPOSE) build

dashboard: ## Levantar el Dashboard Streamlit (http://localhost:8501)
	$(DOCKER_COMPOSE) --profile dashboard up -d dashboard

dashboard-restart: ## Recrear y reiniciar el Dashboard Streamlit
	$(DOCKER_COMPOSE) --profile dashboard up -d --force-recreate dashboard

dashboard-logs: ## Ver logs en vivo del Dashboard
	$(DOCKER_COMPOSE) --profile dashboard logs -f dashboard

stop: ## Detener los contenedores activos
	$(DOCKER_COMPOSE) --profile dashboard down

init-db: ## Inicializar o migrar las tablas de SQLite
	$(DOCKER_COMPOSE) run --rm app python3 -m src.db.schema

daily: ## Ingesta diaria incremental (LIMIT=30)
	$(DOCKER_COMPOSE) run --rm app python3 -m scripts.run_daily_update --limit $(LIMIT)

monthly: ## Rebalanceo mensual ProPicks + señales + IA (LIMIT=30)
	$(DOCKER_COMPOSE) run --rm app python3 -m scripts.run_monthly_rebalance --limit $(LIMIT) --no-sec

propicks: ## Ejecutar las 3 estrategias ProPicks en consola
	$(DOCKER_COMPOSE) run --rm app python3 -m src.models.propicks --limit $(LIMIT) --top-n $(TOP_N)

propicks-refresh: ## Actualizar 10-K, valoraciones y analistas del universo + ProPicks
	$(DOCKER_COMPOSE) run --rm app python3 -m src.models.propicks --refresh-universe-valuations --limit $(LIMIT) --top-n $(TOP_N)

valuation: ## Calcular Valor Justo y Salud Financiera (ej. make valuation SYMBOLS="AAPL MSFT")
	$(DOCKER_COMPOSE) run --rm app python3 -m src.models.valuation --symbols $(SYMBOLS)

13f: ## Descargar portafolios Form 13F desde SEC EDGAR y cruzar con Valor Justo
	$(DOCKER_COMPOSE) run --rm app python3 -m src.ingestion.holdings_13f

ai: ## Generar tesis IA con Gemini (ej. make ai HORIZON=buffett_quality)
	$(DOCKER_COMPOSE) run --rm app python3 -m src.ai_analyst.explainer --horizon $(HORIZON) --top-n $(TOP_N) --no-sec

backtest: ## Ejecutar backtest histórico (ej. make backtest HORIZON=medium_term)
	$(DOCKER_COMPOSE) run --rm app python3 -m src.backtest.engine --horizon $(HORIZON) --top-n $(TOP_N) --years 5 --export

test: ## Ejecutar todas las pruebas unitarias dentro de Docker
	$(DOCKER_COMPOSE) run --rm app python3 -m unittest discover -s tests -v

shell: ## Abrir una consola bash dentro del contenedor
	$(DOCKER_COMPOSE) run --rm app bash
