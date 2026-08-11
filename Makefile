# fluent-speak — everything runs in Docker.

EXTRAS  ?= gpu,dev,piper,edge,xtts
PORT    ?= 8501
SAMPLES ?= 20
MAX_WER ?= 0.10
MAX_WER_VOICE ?= 0.05

.DEFAULT_GOAL := help
.PHONY: help data voices models build up down logs bench bench-voice bench-brain simulate save winner test lint typecheck leaks check fmt shell clean

help: ## Show this help
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

.env:
	@printf 'UID=%s\nGID=%s\n' "$$(id -u)" "$$(id -g)" > .env

data: ## Download the audio samples with their transcripts (OpenSLR, ~530 MB)
	@mkdir -p data
	@test -f data/line_index_male.tsv || \
		curl -sS -o data/line_index_male.tsv https://www.openslr.org/resources/61/line_index_male.tsv
	@test -d data/es_ar_male || { \
		echo "==> Downloading audio (~530 MB)"; \
		curl -sS -o data/es_ar_male.zip https://www.openslr.org/resources/61/es_ar_male.zip; \
		mkdir -p data/es_ar_male && cd data/es_ar_male && unzip -qo ../es_ar_male.zip; }
	@echo "==> $$(ls data/es_ar_male/*.wav | wc -l) samples ready"

build: .env ## Build the image
	@docker compose build

bench: .env data ## Measure every combination (SAMPLES=20 MAX_WER=0.10)
	@docker compose --profile bench run --rm bench --samples $(SAMPLES) --max-wer $(MAX_WER)
	@$(MAKE) --no-print-directory save

save: ## Version the latest benchmark under benchmarks/
	@mkdir -p benchmarks
	@gpu=$$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr ' ' '-' | tr -d '()' | tr 'A-Z' 'a-z' || echo cpu); \
	for source in data/benchmark.json data/benchmark-voice.json data/benchmark-brain.json; do \
		test -f "$$source" || continue; \
		date=$$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['date'][:10])" "$$source"); \
		name=$$(basename "$$source" .json); \
		cp "$$source" "benchmarks/$$date-$$name-$$gpu.json"; \
		echo "==> Saved benchmarks/$$date-$$name-$$gpu.json"; \
	done

MODELS := qwen3.5:0.8b qwen3.5:2b qwen3.5:4b qwen3.5:9b gemma4:e2b-it-qat gemma4:e4b-it-qat gemma4:12b-it-qat gemma3:12b aya-expanse:8b jobautomation/OpenEuroLLM-Spanish qwen3:4b qwen3:8b qwen3:14b qwen2.5:7b-instruct gemma3:4b llama3.1:8b phi4-mini

PIPER_BASE := https://huggingface.co/rhasspy/piper-voices/resolve/main/es/es_ES
PIPER_VOICES := carlfm/x_low/es_ES-carlfm-x_low davefx/medium/es_ES-davefx-medium \
	sharvard/medium/es_ES-sharvard-medium mls_9972/low/es_ES-mls_9972-low

voices: ## Download the local voices the benchmark measures
	@mkdir -p data/voices
	@for v in $(PIPER_VOICES); do \
		n=$$(basename $$v); \
		for ext in onnx onnx.json; do \
			test -f data/voices/$$n.$$ext || { \
				echo "==> Fetching $$n.$$ext"; \
				curl -sfL -o data/voices/$$n.$$ext "$(PIPER_BASE)/$$v.$$ext"; }; \
		done; \
	done
	@echo "==> Voices: $$(ls data/voices | tr '\n' ' ')"

bench-voice: .env voices ## Measure the voice engines (MAX_WER_VOICE=0.05)
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench \
		bench-voice --max-wer $(MAX_WER_VOICE)
	@$(MAKE) --no-print-directory save

models: .env ## Pull into Ollama the models the brain sweep measures
	@docker compose up -d ollama
	@for m in $(MODELS); do \
		echo "==> $$m"; \
		docker compose exec -T ollama ollama pull "$$m" >/dev/null 2>&1 || \
			echo "    could not pull $$m"; \
	done
	@docker compose exec -T ollama ollama list

bench-brain: .env models ## Measure the models that reason
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench bench-brain
	@$(MAKE) --no-print-directory save

simulate: .env ## Two agents talking (OPENING="..." TURNS=10)
	@test -n '$(OPENING)' || { \
		echo '==> No opening: make simulate OPENING="what you want to tell them"'; exit 1; }
	@docker compose up -d redis >/dev/null
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench \
		simulate $(if $(TURNS),--turns $(TURNS),) '$(OPENING)'

winner: .env ## Apply the decision rule to what has already been measured
	@docker compose --profile bench run --rm --entrypoint fluent-speak bench winner --max-wer $(MAX_WER)

up: .env ## Bring everything up and print the interface URL
	@docker compose up -d
	@echo "==> http://localhost:$(PORT)"

down: ## Stop the containers
	@docker compose down

logs: ## Follow the logs
	@docker compose logs -f app

shell: ## A shell inside the container
	@docker compose run --rm --entrypoint sh app

# The tests are not in the image: the project is mounted so it does not have to be
# rebuilt on every change. PYTHONPATH is essential: without it Python imports the
# package installed in the venv, and the build's code would be tested, not the tree's.
IN_PROJECT = docker compose run --rm -v "$(PWD):/app" \
	-e PYTHONPATH=/app/src -e RUFF_CACHE_DIR=/tmp/ruff

test: ## Tests inside the container, with the coverage gate
	@$(IN_PROJECT) --entrypoint python app -m pytest tests/ -q

lint: ## Style and formatting
	@$(IN_PROJECT) --entrypoint ruff app check src/ tests/
	@$(IN_PROJECT) --entrypoint ruff app format --check src/ tests/

typecheck: ## Types, in strict mode
	@$(IN_PROJECT) --entrypoint python app -m mypy

leaks: ## gitleaks over the tree and the whole history, plus the local wordlist
	@tools/check-leaks.sh

check: lint typecheck test ## Everything CI runs, before pushing

fmt: ## Format
	@$(IN_PROJECT) --entrypoint ruff app format src/ tests/

clean: ## Delete local caches
	@find . -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache .mypy_cache .coverage htmlcov
