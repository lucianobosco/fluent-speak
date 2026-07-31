"""Utilidades para procesamiento de audio."""

from __future__ import annotations

import struct
from collections.abc import Iterator

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

# Lo que exigen WebRTC VAD y Whisper
TARGET_RATE = 16000


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 16000, num_channels: int = 1) -> bytes:
    """Convierte PCM crudo (16-bit signed LE) a formato WAV en memoria."""
    wav_buffer = bytearray()

    # RIFF header
    wav_buffer.extend(b"RIFF")
    wav_buffer.extend(struct.pack("<I", 36 + len(pcm_data)))
    wav_buffer.extend(b"WAVE")

    # fmt subchunk
    wav_buffer.extend(b"fmt ")
    wav_buffer.extend(struct.pack("<I", 16))  # Subchunk1Size
    wav_buffer.extend(struct.pack("<H", 1))  # AudioFormat (PCM)
    wav_buffer.extend(struct.pack("<H", num_channels))
    wav_buffer.extend(struct.pack("<I", sample_rate))
    wav_buffer.extend(struct.pack("<I", sample_rate * num_channels * 2))  # ByteRate
    wav_buffer.extend(struct.pack("<H", num_channels * 2))  # BlockAlign
    wav_buffer.extend(struct.pack("<H", 16))  # BitsPerSample

    # data subchunk
    wav_buffer.extend(b"data")
    wav_buffer.extend(struct.pack("<I", len(pcm_data)))
    wav_buffer.extend(pcm_data)

    return bytes(wav_buffer)


def to_mono_16k(pcm_data: bytes, src_rate: int, src_channels: int) -> bytes:
    """Convierte PCM a 16 kHz mono, que es lo único que aceptan el VAD y Whisper.

    Casi ningún dispositivo ALSA abre directamente a 16 kHz mono: el micrófono
    interno de un portátil suele ser estéreo a 44,1 o 48 kHz. Abrir a lo que el
    dispositivo dé y convertir aquí es lo que permite usar cualquiera.

    Args:
        pcm_data: PCM entrelazado, 16-bit signed LE.
        src_rate: Frecuencia de origen.
        src_channels: Canales de origen.

    Returns:
        PCM 16-bit signed LE, mono, a 16 kHz.
    """
    import numpy as np

    if not pcm_data:
        return pcm_data

    muestras = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32)

    if src_channels > 1:
        # Recortar por si el chunk no trae marcos completos
        util = (len(muestras) // src_channels) * src_channels
        muestras = muestras[:util].reshape(-1, src_channels).mean(axis=1)

    if src_rate != TARGET_RATE:
        if src_rate % TARGET_RATE == 0:
            # Ratio entero (48k, 32k): promediar grupos hace de filtro y decima
            factor = src_rate // TARGET_RATE
            util = (len(muestras) // factor) * factor
            muestras = muestras[:util].reshape(-1, factor).mean(axis=1)
        else:
            # 44,1 kHz y demás: interpolación lineal, suficiente para voz
            destino = int(len(muestras) * TARGET_RATE / src_rate)
            muestras = np.interp(
                np.linspace(0, len(muestras) - 1, destino),
                np.arange(len(muestras)),
                muestras,
            )

    return np.clip(muestras, -32768, 32767).astype(np.int16).tobytes()


def apply_gain(pcm_data: bytes, gain: float) -> bytes:
    """Sube o baja el volumen de PCM crudo (16-bit signed LE).

    Sirve para micrófonos que entran demasiado bajos: sin esto el VAD no llega a
    considerarlos voz y no se dispara ningún turno.

    Args:
        pcm_data: PCM 16-bit signed little endian.
        gain: Multiplicador. 1.0 no toca nada, 2.0 duplica la amplitud.

    Returns:
        El PCM amplificado, recortado al rango de 16 bits para no producir ruido
        al desbordar.
    """
    if gain == 1.0 or not pcm_data:
        return pcm_data

    import numpy as np

    samples = np.frombuffer(pcm_data, dtype=np.int16).astype(np.float32) * gain
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


def split_audio_chunks(audio_data: bytes, chunk_size_samples: int = 48000) -> Iterator[bytes]:
    """Divide audio crudo en chunks para procesamiento incremental.

    Args:
        audio_data: PCM data cruda (16-bit signed).
        chunk_size_samples: Tamaño de cada chunk en samples.

    Yields:
        Chunks de audio individuales.
    """
    for i in range(0, len(audio_data), chunk_size_samples):
        yield audio_data[i : i + chunk_size_samples]


def get_device_name_from_index(device_index: int) -> str | None:
    """Obtiene el nombre del dispositivo de audio por su índice."""
    try:
        import sounddevice as sd

        devices = sd.query_devices()
        if device_index < len(devices):
            return devices[device_index]["name"]
    except Exception as exc:  # noqa: BLE001 - consultar dispositivos nunca debe romper la app
        logger.warning(f"No se pudo consultar el dispositivo {device_index}: {exc}")
    return None
