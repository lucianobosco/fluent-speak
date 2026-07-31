"""Diagnóstico de la caja 4: qué contestó, cuánto tardó y qué falló."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median


@dataclass(frozen=True)
class Attempt:
    """Un turno de razonamiento."""

    prompt_chars: int
    reply_chars: int
    first_sentence_s: float
    elapsed_s: float
    tokens: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@dataclass
class Diagnostics:
    """Contadores y últimos turnos. Acotado: vive en memoria."""

    max_history: int = 50
    total: int = 0
    failed: int = 0
    total_tokens: int = 0
    total_elapsed_s: float = 0.0
    history: deque[Attempt] = field(default_factory=deque)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.max_history)

    def record(self, attempt: Attempt) -> None:
        self.total += 1
        if not attempt.ok:
            self.failed += 1
        self.total_tokens += attempt.tokens
        self.total_elapsed_s += attempt.elapsed_s
        self.history.append(attempt)

    @property
    def median_first_sentence_s(self) -> float:
        """Mediana de la espera hasta poder empezar a hablar.

        Mediana y no media: un turno lento aislado —el primero, con el modelo
        cargando— no debería teñir el número que describe la conversación.
        """
        buenos = [a.first_sentence_s for a in self.history if a.ok]
        return median(buenos) if buenos else 0.0

    @property
    def worst_first_sentence_s(self) -> float:
        buenos = [a.first_sentence_s for a in self.history if a.ok]
        return max(buenos) if buenos else 0.0

    @property
    def tokens_per_s(self) -> float:
        return self.total_tokens / self.total_elapsed_s if self.total_elapsed_s else 0.0

    def summary(self) -> dict:
        return {
            "total": self.total,
            "fallidos": self.failed,
            "tokens": self.total_tokens,
            "proceso_s": round(self.total_elapsed_s, 2),
            "primera_frase_s": round(self.median_first_sentence_s, 3),
            "peor_primera_frase_s": round(self.worst_first_sentence_s, 3),
            "tokens_por_s": round(self.tokens_per_s, 1),
        }

    def reset(self) -> None:
        self.total = self.failed = self.total_tokens = 0
        self.total_elapsed_s = 0.0
        self.history.clear()
