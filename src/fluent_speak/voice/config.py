"""Configuration for module 3. Its own, so the module can be used on its own too."""

from __future__ import annotations

import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VoiceConfig:
    """Which engine, which voice and at what speed.

    Attributes:
        engine: "piper" (local, fast), "edge" (over the network) or "xtts"
            (clones a voice).
        voice: What this means depends on the engine. For Piper and XTTS it is a
            path to a file; for edge, a catalogue name like "es-AR-TomasNeural".
        speed: 1.0 is the voice's natural speed.
        device: For the local engines: "auto", "cuda" or "cpu".
        language: Required by the multilingual engines.
        pitch_hz: Raises or lowers the pitch. Only on edge; ±50 Hz is already
            very noticeable.
        volume_pct: Raises or lowers the volume, as a relative percentage.
        speaker: Which speaker_id to use in the Piper voices that ship several.
        variation: How much the intonation varies between Piper runs. Below the
            normal value it sounds flat; above it, unstable.
        cadence: How much the duration of each sound varies in Piper. This is
            what keeps a question from sounding just like a statement.
        pause_s: Silence Piper leaves between sentences.
    """

    engine: str = "piper"
    voice: str = ""
    speed: float = 1.0
    device: str = "auto"
    language: str = "es"
    pitch_hz: int = 0
    volume_pct: int = 0
    speaker: int = 0
    # Piper's own defaults, so that nothing changes unless they are touched
    variation: float = 0.667
    cadence: float = 0.8
    pause_s: float = 0.2

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoiceConfig:
        """Build while ignoring unknown keys, so old TOML files keep working."""
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> VoiceConfig:
        """Read a TOML file with a [voice] section, or its root table."""
        target = Path(path)
        if not target.is_file():
            return cls()
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
        return cls.from_dict(raw.get("voice", raw))
