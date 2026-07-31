"""Enrolamiento de la voz: grabar la referencia contra la que se compara luego.

La referencia depende del micrófono. Una grabada con un micro USB de mesa no
sirve para unos cascos bluetooth: el parecido cae y el sistema te rechaza a vos
mismo. Cada vez que cambies de micrófono habitual, hay que volver a enrolar.

En disco solo queda el vector de 256 dimensiones, nunca el audio.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16000

# Trozos en los que se parte la grabación para promediar varios embeddings.
# Promediar da una referencia mucho más estable que un único fragmento.
SEGUNDOS_POR_TROZO = 3.0

# Por debajo de esto no hay material suficiente para una referencia fiable
MINIMO_SEGUNDOS = 6.0


async def record_reference(
    device_index: int | None = None,
    seconds: float = 12.0,
    input_gain: float = 1.0,
    on_progress: Callable[[float], None] | None = None,
) -> bytes:
    """Graba audio del micrófono para enrolar.

    Args:
        device_index: Micrófono a usar. None = el del sistema.
        seconds: Cuánto grabar.
        input_gain: La misma ganancia que use el VAD, para que el timbre coincida.
        on_progress: Se llama con los segundos grabados hasta ahora.

    Returns:
        PCM 16 kHz mono.
    """
    return await asyncio.to_thread(_grabar, device_index, seconds, input_gain, on_progress)


def _grabar(
    device_index: int | None,
    seconds: float,
    input_gain: float,
    on_progress: Callable[[float], None] | None,
) -> bytes:
    import pyaudio

    from fluent_speak.infrastructure.vad.webrtc_vad import _formato_nativo
    from fluent_speak.shared.audio_utils import apply_gain, to_mono_16k

    audio = pyaudio.PyAudio()
    try:
        info = (
            audio.get_default_input_device_info()
            if device_index is None
            else audio.get_device_info_by_index(device_index)
        )
        src_rate, src_channels = _formato_nativo(info)
        marcos = int(src_rate * 0.1)  # trozos de 100 ms

        stream = audio.open(
            format=pyaudio.paInt16,
            channels=src_channels,
            rate=src_rate,
            input=True,
            frames_per_buffer=marcos,
            input_device_index=int(info["index"]),
        )
        try:
            trozos: list[bytes] = []
            for i in range(int(seconds * 10)):
                crudo = stream.read(marcos, exception_on_overflow=False)
                trozos.append(apply_gain(to_mono_16k(crudo, src_rate, src_channels), input_gain))
                if on_progress is not None:
                    on_progress((i + 1) / 10)
            return b"".join(trozos)
        finally:
            stream.stop_stream()
            stream.close()
    finally:
        audio.terminate()


def enroll(verifier, pcm: bytes) -> tuple[bool, str]:
    """Calcula la referencia a partir del audio grabado y la guarda.

    Args:
        verifier: El ResNetSpeakerVerifier configurado (aporta modelo y ruta).
        pcm: Audio 16 kHz mono del que sacar los embeddings.

    Returns:
        (ok, mensaje) para enseñar tal cual.
    """
    import numpy as np

    segundos = len(pcm) / 2 / SAMPLE_RATE
    if segundos < MINIMO_SEGUNDOS:
        return False, f"Hacen falta al menos {MINIMO_SEGUNDOS:.0f} s y hay {segundos:.1f}"

    muestras = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    por_trozo = int(SEGUNDOS_POR_TROZO * SAMPLE_RATE)

    embeddings = []
    for inicio in range(0, len(muestras) - por_trozo + 1, por_trozo):
        vector = verifier.embedding_for(muestras[inicio : inicio + por_trozo])
        if vector is not None:
            embeddings.append(vector)

    if not embeddings:
        return False, "No se pudo extraer ninguna huella: ¿falta el modelo?"

    # Promediar y normalizar: una sola muestra da una referencia inestable
    referencia = np.mean(np.stack(embeddings), axis=0)
    referencia = referencia / np.linalg.norm(referencia)

    destino = verifier.set_reference(referencia)
    logger.info(f"Voz enrolada con {len(embeddings)} fragmentos en {destino}")
    return True, f"Voz enrolada con {len(embeddings)} fragmentos de {segundos:.0f} s"
