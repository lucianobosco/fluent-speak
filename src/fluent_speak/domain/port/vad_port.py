"""Voice Activity Detection port — define la interfaz para cualquier VAD."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol


class VoiceActivityDetector(Protocol):
    """Interfaz que implementan todos los detectores de actividad de voz.

    El core del sistema habla con este protocolo, nunca con un adapter concreto.
    Para cambiar de proveedor: crea un nuevo archivo en infrastructure/vad/
    e inyectalo en el composition root (DI container).
    """

    async def listen(
        self,
        on_speech_start: Callable[[], None],
        on_speech_end: Callable[[], None],
        silence_threshold_seconds: float = 1.5,
    ) -> None:
        """Escucha el micrófono y notifica eventos de voz.

        Args:
            on_speech_start: Callback cuando se detecta que empieza a hablar.
            on_speech_end: Callback cuando se detecta silencio tras hablar.
            silence_threshold_seconds: Segundos de silencio para considerar fin del habla.
        """
        ...
