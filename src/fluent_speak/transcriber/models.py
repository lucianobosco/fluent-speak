"""Lo que devuelve el transcriptor."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    """Un tramo transcrito, con sus tiempos dentro del audio."""

    start: float
    end: float
    text: str
    # Probabilidad de que el modelo crea que ahí no hay habla
    no_speech_prob: float = 0.0


@dataclass(frozen=True)
class Transcription:
    """Resultado de transcribir un audio.

    Attributes:
        text: El texto, ya sin espacios sobrantes.
        segments: Tramos con tiempos, para alinear o depurar.
        language: Idioma detectado o forzado.
        audio_duration_s: Cuánto duraba el audio.
        elapsed_s: Cuánto costó transcribirlo.
    """

    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    audio_duration_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def empty(self) -> bool:
        """True si no se reconoció nada."""
        return not self.text.strip()

    @property
    def speed_ratio(self) -> float:
        """Cuántas veces más rápido que tiempo real. Menos de 1 es inusable."""
        return self.audio_duration_s / self.elapsed_s if self.elapsed_s else 0.0
