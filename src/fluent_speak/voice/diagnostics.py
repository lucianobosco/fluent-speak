"""Diagnóstico de la caja 3: qué sintetizó, cuánto tardó y qué falló."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Attempt:
    """Un intento de síntesis."""

    chars: int
    audio_s: float
    first_chunk_s: float
    elapsed_s: float
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Diagnostics:
    """Contadores y últimos intentos. Acotado: vive en memoria."""

    max_history: int = 50
    total: int = 0
    failed: int = 0
    total_chars: int = 0
    total_audio_s: float = 0.0
    total_elapsed_s: float = 0.0
    history: deque[Attempt] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.max_history)

    def record(self, attempt: Attempt) -> None:
        self.total += 1
        if not attempt.ok:
            self.failed += 1
        self.total_chars += attempt.chars
        self.total_audio_s += attempt.audio_s
        self.total_elapsed_s += attempt.elapsed_s
        self.history.append(attempt)

    @property
    def average_first_chunk_s(self) -> float:
        """Espera media hasta oír algo. Es lo que se nota al conversar."""
        buenos = [a for a in self.history if a.ok]
        return sum(a.first_chunk_s for a in buenos) / len(buenos) if buenos else 0.0

    @property
    def average_speed_ratio(self) -> float:
        if not self.total_elapsed_s:
            return 0.0
        return self.total_audio_s / self.total_elapsed_s

    def summary(self) -> dict:
        return {
            "total": self.total,
            "fallidos": self.failed,
            "caracteres": self.total_chars,
            "audio_s": round(self.total_audio_s, 2),
            "proceso_s": round(self.total_elapsed_s, 2),
            "primer_audio_s": round(self.average_first_chunk_s, 3),
            "veces_tiempo_real": round(self.average_speed_ratio, 1),
        }

    def reset(self) -> None:
        self.total = self.failed = self.total_chars = 0
        self.total_audio_s = self.total_elapsed_s = 0.0
        self.history.clear()
