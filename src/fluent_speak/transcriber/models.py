"""What the transcriber gives back."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Segment:
    """A transcribed stretch, with its timestamps inside the audio."""

    start: float
    end: float
    text: str
    # How likely the model thinks it is that there is no speech there
    no_speech_prob: float = 0.0


@dataclass(frozen=True)
class Transcription:
    """The result of transcribing one piece of audio.

    Attributes:
        text: The text, already stripped of surrounding whitespace.
        segments: Stretches with timestamps, for alignment or debugging.
        language: Detected or forced language.
        audio_duration_s: How long the audio was.
        elapsed_s: How long transcribing it took.
    """

    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str | None = None
    audio_duration_s: float = 0.0
    elapsed_s: float = 0.0

    @property
    def empty(self) -> bool:
        """True when nothing was recognised."""
        return not self.text.strip()

    @property
    def speed_ratio(self) -> float:
        """How many times faster than real time. Below 1 is unusable."""
        return self.audio_duration_s / self.elapsed_s if self.elapsed_s else 0.0
