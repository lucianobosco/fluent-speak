"""Envolver PCM en un WAV, sin dependencias."""

from __future__ import annotations

import io
import wave


def pcm_to_wav(pcm: bytes, sample_rate: int, channels: int = 1) -> bytes:
    """Añade la cabecera WAV a PCM de 16 bits."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as salida:
        salida.setnchannels(channels)
        salida.setsampwidth(2)
        salida.setframerate(sample_rate)
        salida.writeframes(pcm)
    return buffer.getvalue()
