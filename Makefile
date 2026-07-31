# fluent-speak — atajos para levantar el proyecto sin recordar comandos.
#
#   make            lista lo que se puede hacer
#   make ui         instala si hace falta y abre la interfaz
#   make up         lo mismo pero todo en contenedores

VENV    := .venv
PY      := $(VENV)/bin/python
PIP     := $(VENV)/bin/pip
BIN     := $(VENV)/bin
# `mic` queda fuera del default a propósito: pyaudio se compila y necesita las
# cabeceras de portaudio, así que `make setup` fallaría en una máquina limpia.
# Para el micrófono local está `make setup-mic`.
EXTRAS  ?= cloud,dev
MODEL   ?= llama3.1
PORT    ?= 8501

# El binario hace de testigo: si no está, hay que instalar
STAMP := $(BIN)/fluent-speak

.DEFAULT_GOAL := help
.PHONY: help setup setup-mic check-mic ui listen config devices models test lint fmt \
        up down logs shell pull mic build fix-perms clean reset

help: ## Muestra esta ayuda
	@echo "fluent-speak — make <objetivo>"
	@echo
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'
	@echo
	@echo "Variables: EXTRAS=$(EXTRAS)  MODEL=$(MODEL)  PORT=$(PORT)"

# ─── En el host ──────────────────────────────────────────────────────

$(STAMP):
	@echo "==> Creando entorno virtual e instalando [$(EXTRAS)]"
	@python3 -m venv $(VENV)
	@$(PIP) install --quiet --upgrade pip
	@$(PIP) install --quiet -e ".[$(EXTRAS)]"
	@echo "==> Listo"

setup: $(STAMP) ## Crea el entorno virtual e instala el proyecto

setup-mic: ## Añade el soporte de micrófono local (compila pyaudio)
	@if ! dpkg -s portaudio19-dev >/dev/null 2>&1; then \
		echo "==> Falta portaudio19-dev, necesario para compilar pyaudio."; \
		echo "    Instalalo y volvé a intentar:"; \
		echo; \
		echo "      sudo apt-get install -y portaudio19-dev"; \
		echo; \
		exit 1; \
	fi
	@$(MAKE) --no-print-directory setup EXTRAS=$(EXTRAS),mic

# Los comandos de micrófono fallan con un error de importación poco claro si
# falta el extra; mejor decirlo antes.
check-mic: $(STAMP)
	@$(PY) -c "import pyaudio" 2>/dev/null || { \
		echo "==> Este comando necesita el extra 'mic'. Ejecutá:"; \
		echo; \
		echo "      make setup-mic"; \
		echo; \
		exit 1; \
	}

ui: $(STAMP) ## Abre la interfaz web (configurá los modelos desde ahí)
	@$(BIN)/fluent-speak ui --port $(PORT)

listen: check-mic ## Conversación por voz desde la terminal (necesita micrófono)
	@$(BIN)/fluent-speak listen

config: $(STAMP) ## Muestra la configuración efectiva
	@$(BIN)/fluent-speak config

devices: check-mic ## Lista los micrófonos disponibles
	@$(BIN)/fluent-speak devices

models: $(STAMP) ## Lista los modelos del proveedor LLM configurado
	@$(BIN)/fluent-speak models

# ─── Desarrollo ──────────────────────────────────────────────────────

test: $(STAMP) ## Ejecuta la suite de tests
	@$(BIN)/pytest tests/ -q

lint: $(STAMP) ## Comprueba estilo y formato (lo mismo que el CI)
	@$(BIN)/ruff check src/ tests/
	@$(BIN)/ruff format --check src/ tests/

fmt: $(STAMP) ## Formatea y arregla lo que ruff sepa arreglar
	@$(BIN)/ruff check --fix src/ tests/
	@$(BIN)/ruff format src/ tests/

# ─── En contenedores ─────────────────────────────────────────────────

.env: ## Ids del usuario para que el contenedor acceda al audio del host
	@printf 'UID=%s\nGID=%s\n' "$$(id -u)" "$$(id -g)" > .env

up: .env ## Levanta app + ollama en Docker
	@docker compose up -d
	@echo "==> Interfaz en http://localhost:$(PORT)"
	@echo "==> Si es la primera vez: make pull"

fix-perms: ## Repara los permisos del volumen de modelos (tras cambiar de UID)
	@docker run --rm -v fluent-speak_models:/models alpine \
		chown -R $$(id -u):$$(id -g) /models
	@echo "==> Permisos del volumen de modelos corregidos"

down: ## Para los contenedores (los modelos se conservan)
	@docker compose down

logs: ## Sigue los logs de la app
	@docker compose logs -f app

shell: ## Abre una shell dentro del contenedor de la app
	@docker compose exec app sh

pull: ## Descarga el modelo del LLM dentro de ollama (MODEL=llama3.1)
	@docker compose exec ollama ollama pull $(MODEL)

mic: ## Conversación por voz dentro del contenedor (solo Linux)
	@docker compose --profile mic run --rm mic

build: ## Reconstruye la imagen (EXTRAS=cloud,mic)
	@docker build --build-arg EXTRAS=$(EXTRAS) -t fluent-speak:latest .

# ─── Limpieza ────────────────────────────────────────────────────────

clean: ## Borra cachés de Python y de las herramientas
	@find . -type d -name __pycache__ -prune -exec rm -rf {} +
	@rm -rf .pytest_cache .ruff_cache
	@echo "==> Cachés borradas"

reset: clean ## Además borra el entorno virtual
	@rm -rf $(VENV)
	@echo "==> Entorno virtual borrado (make setup para recrearlo)"
