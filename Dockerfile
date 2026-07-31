# syntax=docker/dockerfile:1

# Imagen del transcriptor y su banco de pruebas.
#
#   docker compose build
#   docker compose run --rm bench      # mide todas las combinaciones
#   docker compose up -d               # abre el benchmark en el navegador
#
# Los modelos NO se hornean: se descargan a un volumen la primera vez. Hornearlos
# multiplicaría el tamaño y obligaría a reconstruir al tocar una línea.

FROM python:3.12-slim AS builder

ARG EXTRAS="gpu"

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv "$VIRTUAL_ENV"

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN if [ -n "$EXTRAS" ]; then pip install --no-cache-dir ".[$EXTRAS]"; \
    else pip install --no-cache-dir .; fi

# ── Imagen final ─────────────────────────────────────────────────────
FROM python:3.12-slim

# ffmpeg: faster-whisper decodifica con él los ficheros ya codificados
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ctranslate2 abre libcublas y libcudnn con dlopen y no las busca en el venv:
# hay que señalarle dónde las dejó pip. Inofensivo si no están.
ENV NVIDIA_LIBS=/opt/venv/lib/python3.12/site-packages/nvidia
ENV LD_LIBRARY_PATH="$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cudnn/lib"

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/huggingface \
    TTS_HOME=/models/coqui \
    # XTTS pide aceptar su licencia por stdin y en un contenedor eso cuelga
    COQUI_TOS_AGREED=1 \
    # numba y matplotlib, que arrastra Coqui, escriben caché al importar y por
    # defecto lo intentan dentro de site-packages, donde no se puede
    NUMBA_CACHE_DIR=/models/numba \
    MPLCONFIGDIR=/models/matplotlib \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY --from=builder /opt/venv /opt/venv

# UID del host: los resultados se escriben en ./data, montado desde fuera
ARG UID=1000
ARG GID=1000
RUN groupadd -g $GID app 2>/dev/null || true \
    && useradd -u $UID -g $GID -m app 2>/dev/null || true \
    && mkdir -p /models && chown -R $UID:$GID /models

WORKDIR /app
COPY --chown=$UID:$GID src/ ./src/
USER $UID:$GID

EXPOSE 8501
ENTRYPOINT ["fluent-speak"]
CMD ["ui", "--port", "8501"]
