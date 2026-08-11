"""Transcriber configuration. Its own, so the module can be used standalone."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class TranscriberConfig:
    """Which model to use, and how.

    Attributes:
        model: "tiny", "base", "small", "medium", "large-v3", "large-v3-turbo".
        device: "auto", "cuda" or "cpu".
        compute_type: "auto", "float16" on GPU, "int8" on CPU (twice as fast).
        language: Forced language. None to detect it.
        initial_prompt: Domain vocabulary. Without it "Python" comes out as "país".
        vad_filter: The model's built-in VAD, trims whatever is not speech.
        condition_on_previous_text: Chains context across segments. False on
            purpose: if the model hallucinates, this way it does not feed on itself.
        no_speech_threshold: Drops segments the model believes carry no speech.
        beam_size: Wider transcribes slightly better and takes slightly longer.
    """

    model: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "auto"
    language: str | None = "es"
    initial_prompt: str = ""
    vad_filter: bool = True
    condition_on_previous_text: bool = False
    no_speech_threshold: float = 0.6
    beam_size: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TranscriberConfig:
        """Build while ignoring unknown keys, so older TOML files keep working."""
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> TranscriberConfig:
        """Read a TOML with a [transcriber] section, or its root."""
        target = Path(path)
        if not target.is_file():
            return cls()
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
        return cls.from_dict(raw.get("transcriber", raw))
