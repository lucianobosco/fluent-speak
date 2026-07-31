"""Speaker verification port — decide si quien habla es el dueño de la voz.

Sin esto, cualquier ruido que el VAD tome por voz acaba en el STT, y Whisper
sobre ruido no devuelve vacío: **alucina**. Suelta muletillas que tiene
sobreaprendidas ("Gracias.", "Y ya está.") y la conversación se llena de frases
que nadie dijo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class SpeakerMatch:
    """Resultado de comparar un audio con la voz de referencia."""

    accepted: bool
    similarity: float | None = None
    reason: str = ""


class SpeakerVerifier(Protocol):
    """Interfaz de los verificadores de locutor.

    Regla de diseño: **ante la duda, aceptar**. Rechazar al propio usuario
    arruina la conversación; colar una frase de más solo molesta.
    """

    async def verify(self, audio_data: bytes, sample_rate: int = 16000) -> SpeakerMatch:
        """Comprueba si el audio es de la voz enrolada.

        Args:
            audio_data: PCM crudo (16-bit signed LE, mono).
            sample_rate: Frecuencia de muestreo del audio.

        Returns:
            SpeakerMatch con la decisión y el parecido, si se pudo calcular.
        """
        ...
