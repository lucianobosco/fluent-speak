"""What module 3 returns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Speech:
    """Synthesised audio and what it cost to produce.

    Attributes:
        audio: The bytes, in whatever format `format` says.
        format: "wav" or "mp3". Check it before playing back: not every engine
            returns the same thing.
        sample_rate: Sample rate of the generated audio.
        first_chunk_s: How long the first chunk took to come out. This is what
            you notice in a conversation: if the engine yields while it is still
            synthesising, playback can start before it finishes.
        elapsed_s: Total time until the whole audio is available.
    """

    audio: bytes
    format: str = "wav"
    sample_rate: int = 22050
    first_chunk_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def duration_s(self) -> float:
        """Seconds of audio generated. Zero when it cannot be known without decoding."""
        from fluent_speak.transcriber.audio import duration_of_encoded

        return duration_of_encoded(self.audio)

    @property
    def speed_ratio(self) -> float:
        """How many times faster than real time. Below 1 it is no use for talking."""
        duration = self.duration_s
        return duration / self.elapsed_s if self.elapsed_s and duration else 0.0

    @property
    def empty(self) -> bool:
        return not self.audio
