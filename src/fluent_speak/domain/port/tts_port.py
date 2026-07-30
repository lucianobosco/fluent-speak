"""Text-to-Speech port — define la interfaz para cualquier proveedor TTS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SynthesisResult:
    """Resultado de una síntesis TTS."""

    audio_data: bytes
    format: str = "wav"
    sample_rate: int = 24000
    duration: float | None = None


class TextToSpeechProvider(Protocol):
    """Interfaz que implementan todos los proveedores de TTS.

    El core del sistema habla con este protocolo, nunca con un adapter concreto.
    Para cambiar de proveedor: crea un nuevo archivo en infrastructure/tts/
    e inyectalo en el composition root (DI container).
    """

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        **kwargs,
    ) -> SynthesisResult:
        """Convierte texto a audio sintetizado.

        Args:
            text: Texto a convertir a voz.
            voice: Voz a usar (None = voz por defecto del provider).
            speed: Velocidad de habla (1.0 = normal).

        Returns:
            SynthesisResult con los bytes de audio y metadatos.
        """
        ...
