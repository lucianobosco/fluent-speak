"""Transcriber diagnostics: what it did, how long it took and what it dropped.

Without this the module is opaque: there is no telling whether it is slow because
the model is loading, because the audio is long, or because garbage is coming
in. It lives inside the module so that whoever uses it does not have to set up
their own bookkeeping.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Attempt:
    """One transcription attempt, whether or not any text came out of it."""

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
    """Counters and the most recent attempts. Bounded: it lives in memory."""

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
        """Times faster than real time. Below 1 it is no good for conversation."""
        if not self.total_elapsed_s:
            return 0.0
        return self.total_audio_s / self.total_elapsed_s

    @property
    def empty_rate(self) -> float:
        """Share of attempts that returned nothing.

        A high value usually means noise or silence is coming in, not that the
        model is failing.
        """
        return self.empty / self.total if self.total else 0.0

    def summary(self) -> dict[str, float]:
        """Flat summary, ready to display or serialise."""
        return {
            "total": self.total,
            "empty": self.empty,
            "failed": self.failed,
            "audio_s": round(self.total_audio_s, 2),
            "elapsed_s": round(self.total_elapsed_s, 2),
            "realtime_factor": round(self.average_speed_ratio, 1),
            "empty_rate": round(self.empty_rate, 2),
        }

    def reset(self) -> None:
        self.total = self.empty = self.failed = 0
        self.total_audio_s = self.total_elapsed_s = 0.0
        self.history.clear()
