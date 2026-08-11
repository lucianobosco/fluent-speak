"""Runs the benchmark: every combination against the very same samples.

One combination at a time, releasing the GPU in between: if two models share
memory, the timings stop being comparable.
"""

from __future__ import annotations

import gc
import json
import subprocess
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fluent_speak.benchmark.dataset import Sample
from fluent_speak.benchmark.wer import word_error_rate
from fluent_speak.transcriber import Transcriber, TranscriberConfig


@dataclass(frozen=True)
class Combo:
    """One configuration to measure."""

    model: str
    device: str
    compute_type: str

    @property
    def label(self) -> str:
        return f"{self.model} · {self.device} · {self.compute_type}"


@dataclass
class ComboResult:
    """What came out of measuring one combination."""

    model: str
    device: str
    compute_type: str
    wer: float = 0.0
    samples: int = 0
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    load_s: float = 0.0
    vram_mb: int = 0
    error: str | None = None
    transcriptions: list[dict[str, Any]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.model} · {self.device} · {self.compute_type}"

    @property
    def speed_ratio(self) -> float:
        """How many times faster than real time. Below 1 it is useless for talking."""
        return self.audio_s / self.elapsed_s if self.elapsed_s else 0.0

    @property
    def s_per_audio_s(self) -> float:
        """Seconds of processing per second of audio. Lower is better."""
        return self.elapsed_s / self.audio_s if self.audio_s else 0.0


def vram_used_mb() -> int:
    """VRAM in use right now, in MB. Zero if there is no GPU or no nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 - no GPU or no nvidia-smi: report zero
        return 0


def run_combo(
    combo: Combo,
    samples: list[Sample],
    *,
    language: str | None = "es",
    initial_prompt: str = "",
    on_progress: Callable[[int, int], None] | None = None,
) -> ComboResult:
    """Measure one combination over every sample.

    The model is loaded outside the loop so that its cost does not blend into the
    transcription cost, and the first sample doubles as a warm-up.
    """
    import asyncio

    result = ComboResult(combo.model, combo.device, combo.compute_type)
    vram_before = vram_used_mb()

    config = TranscriberConfig(
        model=combo.model,
        device=combo.device,
        compute_type=combo.compute_type,
        language=language,
        initial_prompt=initial_prompt,
    )
    transcriber = Transcriber(config)

    try:
        load_started = time.monotonic()
        transcriber.warm_up()
        result.load_s = time.monotonic() - load_started
        result.vram_mb = max(0, vram_used_mb() - vram_before)

        error_total = 0.0
        for index, sample in enumerate(samples, start=1):
            audio = sample.audio_path.read_bytes()
            transcript = asyncio.run(transcriber.transcribe(audio))

            measured = word_error_rate(sample.reference, transcript.text)
            error_total += measured.wer
            result.samples += 1
            result.elapsed_s += transcript.elapsed_s
            result.audio_s += _wav_duration_s(sample.audio_path)
            result.transcriptions.append(
                {
                    "id": sample.id,
                    "reference": sample.reference,
                    "transcribed": transcript.text,
                    "wer": round(measured.wer, 4),
                }
            )
            if on_progress is not None:
                on_progress(index, len(samples))

        result.wer = error_total / result.samples if result.samples else 1.0
    except Exception as exc:  # noqa: BLE001 - one broken combination must not stop the sweep
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        # Release the GPU before the next combination
        del transcriber
        gc.collect()

    return result


def run_all(
    combos: Iterable[Combo],
    samples: list[Sample],
    *,
    language: str | None = "es",
    initial_prompt: str = "",
    on_combo: Callable[[Combo, ComboResult], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[ComboResult]:
    """Walk through every combination, one at a time."""
    results = []
    for combo in combos:
        result = run_combo(
            combo,
            samples,
            language=language,
            initial_prompt=initial_prompt,
            on_progress=on_progress,
        )
        results.append(result)
        if on_combo is not None:
            on_combo(combo, result)
    return results


def save(results: list[ComboResult], path: str | Path) -> Path:
    """Store the results as JSON, with a timestamp."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
                "results": [asdict(r) for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return target


def load(path: str | Path) -> list[ComboResult]:
    """Read back saved results."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [ComboResult(**r) for r in raw.get("results", [])]


def pick_winner(
    results: list[ComboResult], max_wer: float = 0.10
) -> tuple[ComboResult | None, str]:
    """Apply the rule: drop anything above the error ceiling and, among the rest,
    take the fastest one.

    Returns:
        The winner and an explanation. If nobody stays under the ceiling the
        winner is None: better to say so than to crown the least bad one.
    """
    valid = [r for r in results if r.error is None and r.samples > 0]
    if not valid:
        return None, "No combination managed to run."

    eligible = [r for r in valid if r.wer <= max_wer]
    if not eligible:
        best = min(valid, key=lambda r: r.wer)
        return None, (
            f"None came in under {max_wer:.0%} WER. The most faithful was "
            f"{best.label}, at {best.wer:.1%}."
        )

    winner = min(eligible, key=lambda r: r.s_per_audio_s)
    dropped = len(valid) - len(eligible)
    return winner, (
        f"{winner.label}: {winner.wer:.1%} WER and {winner.speed_ratio:.1f}× "
        f"realtime. The fastest of the {len(eligible)} that come in under "
        f"{max_wer:.0%}; {dropped} were left out for high error."
    )


def _wav_duration_s(path: Path) -> float:
    import wave

    try:
        with wave.open(str(path)) as w:
            return float(w.getnframes()) / float(w.getframerate())
    except (OSError, wave.Error):
        return 0.0
