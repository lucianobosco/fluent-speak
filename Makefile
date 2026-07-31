# fluent-speak — todo corre en Docker.

EXTRAS  ?= gpu,dev,piper,edge,xtts
PORT    ?= 8501
SAMPLES ?= 20
MAX_WER ?= 0.10
MAX_WER_VOZ ?= 0.05

.DEFAULT_GOAL := help
.PHONY: help data voces modelos build up down logs bench bench-voice bench-brain simulate save winner test lint fmt shell clean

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
	@$(MAKE) --no-print-directory save

save: ## Versiona el último benchmark en benchmarks/
	@mkdir -p benchmarks
	@gpu=$$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '-' | tr -d '()' | tr 'A-Z' 'a-z' || echo cpu); \
	for origen in data/benchmark.json data/benchmark-voz.json data/benchmark-cerebro.json; do \
		test -f "$$origen" || continue; \
		fecha=$$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['fecha'][:10])" "$$origen"); \
		nombre=$$(basename "$$origen" .json); \
		cp "$$origen" "benchmarks/$$fecha-$$nombre-$$gpu.json"; \
		echo "==> Guardado benchmarks/$$fecha-$$nombre-$$gpu.json"; \
	done

MODELOS := qwen3.5:0.8b qwen3.5:2b qwen3.5:4b qwen3.5:9b gemma4:e2b-it-qat gemma4:e4b-it-qat gemma4:12b-it-qat gemma3:12b aya-expanse:8b jobautomation/OpenEuroLLM-Spanish qwen3:4b qwen3:8b qwen3:14b qwen2.5:7b-instruct gemma3:4b llama3.1:8b phi4-mini

PIPER_BASE := https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES
PIPER_VOCES := carlfm/x_low/es_ES-carlfm-x_low davefx/medium/es_ES-davefx-medium \
	sharvard/medium/es_ES-sharvard-medium mls_9972/low/es_ES-mls_9972-low

voces: ## Descarga las voces locales que mide el benchmark
	@mkdir -p data/voces
	@for v in $(PIPER_VOCES); do \
		n=$$(basename $$v); \
		for ext in onnx onnx.json; do \
			test -f data/voces/$$n.$$ext || { \
				echo "==> Bajando $$n.$$ext"; \
				curl -sfL -o data/voces/$$n.$$ext "$(PIPER_BASE)/$$v.$$ext"; }; \
		done; \
	done
	@echo "==> Voces: $$(ls data/voces | tr '\n' ' ')"

bench-voice: .env voces ## Mide los motores de voz (MAX_WER_VOZ=0.05)
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench \
		bench-voice --max-wer $(MAX_WER_VOZ)
	@$(MAKE) --no-print-directory save

modelos: .env ## Descarga en Ollama los modelos que mide el barrido del cerebro
	@docker compose up -d ollama
	@for m in $(MODELOS); do \
		echo "==> $$m"; \
		docker compose exec -T ollama ollama pull "$$m" >/dev/null 2>&1 || \
			echo "    no se pudo bajar $$m"; \
	done
	@docker compose exec -T ollama ollama list

bench-brain: .env modelos ## Mide los modelos que razonan
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench bench-brain
	@$(MAKE) --no-print-directory save

simulate: .env ## Dos agentes conversando (APERTURA="..." TURNOS=10)
	@test -n '$(APERTURA)' || { \
		echo '==> Falta la apertura: make simulate APERTURA="lo que querés decirles"'; exit 1; }
	@docker compose up -d redis >/dev/null
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench \
		simulate $(if $(TURNOS),--turnos $(TURNOS),) '$(APERTURA)'

winner: .env ## Aplica la regla de decisión a lo ya medido
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench winner --max-wer $(MAX_WER)

up: .env ## Levanta todo y abre la interfaz en el navegador
	@docker compose up -d
	@echo "==> http://localhost:$(PORT)"

down: ## Para los contenedores
	@docker compose down

logs: ## Sigue los logs
	@docker compose logs -f app

shell: ## Una shell dentro del contenedor
	@docker compose run --rm --entrypoint sh app

# Los tests no van en la imagen: se monta el proyecto para no reconstruirla en
# cada cambio. PYTHONPATH es imprescindible: sin él Python importa el paquete
# instalado en el venv y se probaría el código del build, no el del árbol.
EN_PROYECTO = docker compose run --rm -v "$(PWD):/app" \
	-e PYTHONPATH=/app/src -e RUFF_CACHE_DIR=/tmp/ruff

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
