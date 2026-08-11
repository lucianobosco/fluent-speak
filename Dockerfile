# syntax=docker/dockerfile:1

# Image for the voice assistant and its test bench.
#
#   docker compose build
#   docker compose run --rm bench      # measures every combination
#   docker compose up -d               # opens the benchmark in the browser
#
# The models are NOT baked in: they are downloaded to a volume the first time.
# Baking them would multiply the size and force a rebuild over a one-line change.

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

# ── Final image ──────────────────────────────────────────────────────
FROM python:3.12-slim

# ffmpeg: faster-whisper uses it to decode already-encoded files
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# ctranslate2 opens libcublas and libcudnn with dlopen and does not look inside
# the venv: it has to be told where pip left them. Harmless if they are absent.
ENV NVIDIA_LIBS=/opt/venv/lib/python3.12/site-packages/nvidia
ENV LD_LIBRARY_PATH="$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cudnn/lib"

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/models/huggingface \
    TTS_HOME=/models/coqui \
    # XTTS asks for licence acceptance on stdin, which hangs in a container
    COQUI_TOS_AGREED=1 \
    # numba and matplotlib, which Coqui drags in, write a cache on import and by
    # default try to do it inside site-packages, where they cannot
    NUMBA_CACHE_DIR=/models/numba \
    MPLCONFIGDIR=/models/matplotlib \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY --from=builder /opt/venv /opt/venv

# The host's UID: results are written into ./data, mounted from outside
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
