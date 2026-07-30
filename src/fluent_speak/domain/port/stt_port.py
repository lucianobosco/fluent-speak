"""Speech-to-Text port — define la interfaz para cualquier proveedor STT."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Transcript:
    """Resultado de una transcripción STT."""

    text: str
    timings: list[dict] | None = None
    language: str | None = None


class SpeechToTextProvider(Protocol):
    """Interfaz que implementan todos los proveedores de STT.

    El core del sistema habla con este protocolo, nunca con un adapter concreto.
    Para cambiar de proveedor: crea un nuevo archivo en infrastructure/stt/
    e inyectalo en el composition root (DI container).
    """

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
        **kwargs,
    ) -> Transcript:
        """Transcribe audio a texto.

        Args:
            audio_data: Bytes de audio crudo (PCM, 16kHz, mono).
            sample_rate: Sample rate del audio.
            language: Idioma forzado (None = auto-detect).

        Returns:
            Transcript con el texto transcrito y metadatos.
        """
        ...
