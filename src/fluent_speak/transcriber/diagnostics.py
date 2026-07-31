"""Diagnóstico del transcriptor: qué hizo, cuánto tardó y qué descartó.

Sin esto la caja es opaca: no se sabe si va lenta porque el modelo carga, porque
el audio es largo o porque llega basura. Vive dentro del módulo para que quien
lo use no tenga que montar su propio registro.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Attempt:
    """Un intento de transcripción, salga texto o no."""

    audio_duration_s: float
    elapsed_s: float
    text: str
    language: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def empty(self) -> bool:
        return self.ok and not self.text.strip()


@dataclass
class Diagnostics:
    """Contadores y últimos intentos. Acotado: vive en memoria."""

    max_history: int = 50
    total: int = 0
    empty: int = 0
    failed: int = 0
    total_audio_s: float = 0.0
    total_elapsed_s: float = 0.0
    history: deque[Attempt] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.max_history)

    def record(self, attempt: Attempt) -> None:
        self.total += 1
        if not attempt.ok:
            self.failed += 1
        elif attempt.empty:
            self.empty += 1
        self.total_audio_s += attempt.audio_duration_s
        self.total_elapsed_s += attempt.elapsed_s
        self.history.append(attempt)

    @property
    def average_speed_ratio(self) -> float:
        """Veces más rápido que tiempo real. Por debajo de 1 no sirve para hablar."""
        if not self.total_elapsed_s:
            return 0.0
        return self.total_audio_s / self.total_elapsed_s

    @property
    def empty_rate(self) -> float:
        """Proporción de intentos que no devolvieron nada.

        Alta suele significar que llega ruido o silencio, no que el modelo falle.
        """
        return self.empty / self.total if self.total else 0.0

    def summary(self) -> dict:
        """Resumen plano, listo para enseñar o serializar."""
        return {
            "total": self.total,
            "vacíos": self.empty,
            "fallidos": self.failed,
            "audio_s": round(self.total_audio_s, 2),
            "proceso_s": round(self.total_elapsed_s, 2),
            "veces_tiempo_real": round(self.average_speed_ratio, 1),
            "tasa_vacíos": round(self.empty_rate, 2),
        }

    def reset(self) -> None:
        self.total = self.empty = self.failed = 0
        self.total_audio_s = self.total_elapsed_s = 0.0
        self.history.clear()
