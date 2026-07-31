"""Audio samples paired with what was actually said in them.

Without a reference transcription you cannot measure fidelity, only eyeball the
result. The default corpus is OpenSLR's SLR61: Rioplatense Spanish recorded by
real people, with its exact text.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    """One audio file and what was really said in it."""

    audio_path: Path
    reference: str

    @property
    def id(self) -> str:
        return self.audio_path.stem


def load_openslr(
    audio_dir: str | Path,
    index_path: str | Path,
    limit: int | None = None,
    seed: int = 7,
) -> list[Sample]:
    """Load samples in the OpenSLR layout: a TSV of id and text, plus loose WAVs.

    Args:
        audio_dir: Folder holding the .wav files.
        index_path: Two-column TSV, identifier and transcription.
        limit: How many to return. None means all of them.
        seed: Sampling seed, so the benchmark stays repeatable.

    Returns:
        The samples whose audio actually exists on disk.
    """
    folder = Path(audio_dir)
    samples: list[Sample] = []

    for line in Path(index_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        identificador, text = parts[0].strip(), parts[1].strip()
        wav = folder / f"{identificador}.wav"
        if wav.is_file():
            samples.append(Sample(wav, text))

    if limit is not None and len(samples) > limit:
        # Fixed sampling: the same seed yields the same subset, so runs can be
        # compared against each other
        samples = random.Random(seed).sample(samples, limit)

    return samples


def total_duration_s(samples: list[Sample]) -> float:
    """Seconds of audio the samples add up to."""
    import wave

    total = 0.0
    for sample in samples:
        try:
            with wave.open(str(sample.audio_path)) as w:
                total += w.getnframes() / w.getframerate()
        except (OSError, wave.Error):
            continue
    return total
