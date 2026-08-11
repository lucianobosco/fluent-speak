"""Module 4 diagnostics: what it answered, how long it took and what failed."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Any


@dataclass(frozen=True)
class Attempt:
    """One reasoning turn."""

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
    """Counters and the most recent turns. Bounded: it lives in memory."""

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
        """Median of the wait until speaking can start.

        Median and not mean: one isolated slow turn —the first one, with the
        model still loading— should not colour the number that describes the
        conversation.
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

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "failed": self.failed,
            "tokens": self.total_tokens,
            "elapsed_s": round(self.total_elapsed_s, 2),
            "first_sentence_s": round(self.median_first_sentence_s, 3),
            "worst_first_sentence_s": round(self.worst_first_sentence_s, 3),
            "tokens_per_s": round(self.tokens_per_s, 1),
        }

    def reset(self) -> None:
        self.total = self.failed = self.total_tokens = 0
        self.total_elapsed_s = 0.0
        self.history.clear()
