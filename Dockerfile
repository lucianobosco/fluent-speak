# syntax=docker/dockerfile:1

# Imagen de fluent-speak.
#
# El perfil se elige con --build-arg EXTRAS:
#   ""            núcleo: ollama + faster-whisper + edge-tts   (~1 GB)
#   "cloud"       + OpenAI / Groq
#   "mic"         + captura de micrófono local (pyaudio, webrtcvad)
#   "gpu"         + cuBLAS y cuDNN para que Whisper corra en la GPU
#   "cloud,mic"   combinaciones separadas por coma
#   "tts-local"   + Coqui TTS, que arrastra torch (~+2 GB con la rueda CPU)
#
#   docker build --build-arg EXTRAS=cloud,mic -t fluent-speak .
#
# Los modelos NO se hornean en la imagen: se descargan a un volumen la primera
# vez (ver docker-compose.yml). Hornearlos multiplicaría por diez el tamaño y
# obligaría a reconstruir todo al tocar una línea de Python.

# ── Etapa de construcción ────────────────────────────────────────────
FROM python:3.12-slim AS builder

ARG EXTRAS=""

# gcc y portaudio19-dev solo hacen falta para compilar pyaudio/webrtcvad;
# se quedan en esta etapa y no llegan a la imagen final.
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        portaudio19-dev \
    && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv "$VIRTUAL_ENV"

# torch se instala aparte y desde el índice de CPU: la rueda por defecto trae
# CUDA y pesa unos 2,5 GB. Solo se necesita si se pide el extra tts-local.
# La rueda por defecto de torch trae CUDA y pesa ~2,5 GB; la de CPU, 200 MB.
# Con el extra `gpu` se quiere la de CUDA (XTTS en CPU tarda segundos por frase);
# sin él, la ligera.
RUN if echo ",$EXTRAS," | grep -q ",tts-local,"; then \
        if echo ",$EXTRAS," | grep -q ",gpu,"; then \
            pip install --no-cache-dir torch torchaudio; \
        else \
            pip install --no-cache-dir torch torchaudio \
                --index-url https://download.pytorch.org/whl/cpu; \
        fi; \
    fi

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/

RUN if [ -n "$EXTRAS" ]; then \
        pip install --no-cache-dir ".[$EXTRAS]"; \
    else \
        pip install --no-cache-dir .; \
    fi

# ── Imagen final ─────────────────────────────────────────────────────
FROM python:3.12-slim

# libportaudio2: runtime de pyaudio (el -dev solo hacía falta para compilar)
# ffmpeg: decodificación de audio de faster-whisper y reproducción con ffplay
# libasound2-plugins trae el puente ALSA->PulseAudio. Sin él solo se ven las
# tarjetas crudas (hw:), no los cascos que gestiona PulseAudio.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libportaudio2 \
        libsndfile1 \
        libasound2-plugins \
    && rm -rf /var/lib/apt/lists/*

# Que ALSA use PulseAudio por defecto dentro del contenedor
RUN printf 'pcm.!default { type pulse }\nctl.!default { type pulse }\n' > /etc/asound.conf

# ctranslate2 abre libcublas y libcudnn con dlopen y no las busca en el venv,
# así que hay que señalarle dónde las dejó pip (extra `gpu`). Es inofensivo
# cuando no están: el enlazador ignora los directorios que no existen.
ENV NVIDIA_LIBS=/opt/venv/lib/python3.12/site-packages/nvidia
ENV LD_LIBRARY_PATH="$NVIDIA_LIBS/cublas/lib:$NVIDIA_LIBS/cudnn/lib"

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Caché de modelos: montá un volumen aquí para no volver a descargarlos
    HF_HOME=/models/huggingface \
    TTS_HOME=/models/coqui \
    # numba y matplotlib (los arrastra Coqui vía librosa) escriben caché al importar
    # y por defecto lo intentan dentro de site-packages, donde el usuario sin
    # privilegios no puede: sin esto, `from TTS.api import TTS` revienta.
    NUMBA_CACHE_DIR=/models/numba \
    MPLCONFIGDIR=/models/matplotlib \
    # Coqui XTTS pide aceptar su licencia por stdin y colgaría el arranque
    COQUI_TOS_AGREED=1 \
    # Sin navegador que abrir, y accesible desde fuera del contenedor
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

COPY --from=builder /opt/venv /opt/venv

# Usuario sin privilegios, con el UID del host: el socket y la cookie de
# PulseAudio son del usuario que lanzó la sesión y tienen permisos 600, así que
# sin coincidir el UID no hay audio. El grupo `audio` da acceso a /dev/snd.
ARG UID=1000
ARG GID=1000
RUN groupadd -g $GID fluent 2>/dev/null || groupmod -n fluent $(getent group $GID | cut -d: -f1) \
    && useradd -u $UID -g $GID -G audio -m fluent \
    && mkdir -p /models/numba /models/matplotlib \
    && chown -R fluent:fluent /models

WORKDIR /app
COPY --chown=fluent:fluent config/ ./config/
COPY --chown=fluent:fluent src/ ./src/

USER fluent

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

ENTRYPOINT ["fluent-speak"]
CMD ["ui", "--port", "8501"]
