# fluent-speak — todo corre en Docker.

EXTRAS  ?= gpu,dev
PORT    ?= 8501
SAMPLES ?= 20
MAX_WER ?= 0.10

.DEFAULT_GOAL := help
.PHONY: help data build up down logs bench winner test lint fmt shell clean

help: ## Muestra esta ayuda
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

.env:
	@printf 'UID=%s\nGID=%s\n' "$$(id -u)" "$$(id -g)" > .env

data: ## Descarga las muestras de audio con su transcripción (OpenSLR, ~530 MB)
	@mkdir -p data
	@test -f data/line_index_male.tsv || \
		curl -sS -o data/line_index_male.tsv https://www.openslr.org/resources/61/line_index_male.tsv
	@test -d data/es_ar_male || { \
		echo "==> Descargando audio (~530 MB)"; \
		curl -sS -o data/es_ar_male.zip https://www.openslr.org/resources/61/es_ar_male.zip; \
		mkdir -p data/es_ar_male && cd data/es_ar_male && unzip -qo ../es_ar_male.zip; }
	@echo "==> $$(ls data/es_ar_male/*.wav | wc -l) muestras listas"

build: .env ## Construye la imagen
	@docker compose build

bench: .env data ## Mide todas las combinaciones (SAMPLES=20 MAX_WER=0.10)
	@docker compose --profile bench run --rm bench --samples $(SAMPLES) --max-wer $(MAX_WER)

winner: .env ## Aplica la regla de decisión a lo ya medido
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench winner --max-wer $(MAX_WER)

up: .env ## Abre el benchmark en el navegador
	@docker compose up -d
	@echo "==> http://localhost:$(PORT)"

down: ## Para los contenedores
	@docker compose down

logs: ## Sigue los logs
	@docker compose logs -f app

shell: ## Una shell dentro del contenedor
	@docker compose run --rm --entrypoint sh app

# Los tests no van en la imagen: se monta el proyecto para no reconstruir
# la imagen en cada cambio de un test.
EN_PROYECTO = docker compose run --rm -v "$(PWD):/app" -e RUFF_CACHE_DIR=/tmp/ruff

test: ## Tests dentro del contenedor
	@$(EN_PROYECTO) --entrypoint python app -m pytest tests/ -q

lint: ## Estilo y formato
	@$(EN_PROYECTO) --entrypoint ruff app check src/ tests/
	@$(EN_PROYECTO) --entrypoint ruff app format --check src/ tests/

fmt: ## Formatea
	@$(EN_PROYECTO) --entrypoint ruff app format src/ tests/

clean: ## Borra cachés locales
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache
