"""Benchmark for module 3.

The quality of a voice cannot be measured on its own, but its **intelligibility**
can: a known text is synthesized, transcribed back with module 2, and the WER is
measured against the original. If the transcriber cannot understand the voice, a
person is not going to understand it well either.

What this does not measure is whether it sounds natural or robotic. For that the
samples are saved so they can be listened to.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fluent_speak.benchmark.runner import vram_used_mb
from fluent_speak.benchmark.wer import normalize, word_error_rate
from fluent_speak.transcriber import Transcriber, TranscriberConfig
from fluent_speak.voice import Voice, VoiceConfig

# Sentences with technical vocabulary and voseo: this is what will actually be said.
# Half of them are statements packed with technical vocabulary, which is where the
# WER breaks down, and half are questions, which the WER does not judge but the ear
# does: a voice that fails to raise its intonation at the end sounds robotic even
# when every word is perfectly understandable.
PHRASES = [
    "Explicame qué es una lista por comprensión en Python.",
    "Revisá los logs del deploy y decime si hay errores.",
    "El pull request de ayer ya está mergeado en la rama principal.",
    "Necesito consultar el bucket de BigQuery antes de cerrar el sprint.",
    "Mirá el ticket del backlog, creo que está mal estimado.",
    "Hola, ¿me escuchás bien?",
    "¿Querés que le pase los tests antes de mergear?",
    "¿Y si en vez de tocar la caché arreglamos la consulta?",
]

# English terms are counted apart from the WER because they are what tells voices
# apart: a voice that reads "Python" as if it were Spanish sinks exactly the words
# that matter most in a conversation about programming.
ENGLISH_TERMS = [
    "Python",
    "logs",
    "deploy",
    "pull request",
    "mergeado",
    "bucket",
    "BigQuery",
    "sprint",
    "ticket",
    "backlog",
    "tests",
    "mergear",
]


def _english_in(phrase: str) -> list[str]:
    """Which English terms the sentence contains."""
    said = normalize(phrase)
    return [t for t in ENGLISH_TERMS if normalize(t) in said]


def _english_lost_in(phrase: str, understood: str) -> list[str]:
    """Of the English terms in the sentence, the ones that did not survive."""
    returned = normalize(understood)
    return [t for t in _english_in(phrase) if normalize(t) not in returned]


@dataclass
class VoiceResult:
    """What came out of measuring one engine with one voice."""

    engine: str
    voice: str
    speaker: int = 0
    wer: float = 0.0
    phrases: int = 0
    audio_s: float = 0.0
    elapsed_s: float = 0.0
    first_chunk_s: float = 0.0
    load_s: float = 0.0
    vram_mb: int = 0
    sample_path: str = ""
    question_sample_path: str = ""
    error: str | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    english_total: int = 0
    english_ok: int = 0
    english_lost: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        name = Path(self.voice).stem if "/" in self.voice else self.voice
        if self.speaker:
            name = f"{name}#{self.speaker}"
        return f"{self.engine} · {name}"

    @property
    def english_ratio(self) -> float:
        """Share of English terms that made it through."""
        return self.english_ok / self.english_total if self.english_total else 0.0

    @property
    def speed_ratio(self) -> float:
        return self.audio_s / self.elapsed_s if self.elapsed_s else 0.0


def run_voice(
    config: VoiceConfig,
    transcriber: Transcriber,
    *,
    phrases: list[str] | None = None,
    samples_dir: str | Path = "data/samples",
) -> VoiceResult:
    """Measure one engine: make it talk and check whether it can be understood.

    Args:
        config: Engine and voice to measure.
        transcriber: Module 2, already built, acting as the ear.
        phrases: What to say. The ones in this module by default.
        samples_dir: Where to drop an audio sample so it can be listened to.
    """
    import time

    # `is not None` rather than a truthiness check: an explicit empty list means
    # there is nothing to measure, and silently substituting the defaults for it
    # would report numbers for phrases the caller never asked about.
    phrases = phrases if phrases is not None else PHRASES
    result = VoiceResult(engine=config.engine, voice=config.voice, speaker=config.speaker)
    vram_before = vram_used_mb()

    try:
        voice = Voice(config)
        started = time.monotonic()
        voice.warm_up()
        result.load_s = time.monotonic() - started
        result.vram_mb = max(0, vram_used_mb() - vram_before)

        errors = 0.0
        for index, phrase in enumerate(phrases):
            speech = asyncio.run(voice.say(phrase))
            returned = asyncio.run(transcriber.transcribe(speech.audio))
            measured = word_error_rate(phrase, returned.text)

            lost = _english_lost_in(phrase, returned.text)
            result.english_total += len(_english_in(phrase))
            result.english_ok += len(_english_in(phrase)) - len(lost)
            result.english_lost.extend(lost)

            errors += measured.wer
            result.phrases += 1
            result.audio_s += speech.duration_s
            result.elapsed_s += speech.elapsed_s
            result.first_chunk_s += speech.first_chunk_s
            result.samples.append(
                {
                    "said": phrase,
                    "understood": returned.text,
                    "wer": round(measured.wer, 4),
                    "first_chunk_s": round(speech.first_chunk_s, 3),
                    "english_lost": lost,
                }
            )

            # Two samples are kept per voice: a sentence full of loanwords, which
            # is where you hear whether it pronounces English, and a question,
            # which is where you hear whether it raises the intonation or reads
            # the line flat
            is_question = "?" in phrase
            if index == 0 or (is_question and not result.question_sample_path):
                target = Path(samples_dir)
                target.mkdir(parents=True, exist_ok=True)
                suffix = "-question" if index else ""
                speaker_id = f"-{config.speaker}" if config.speaker else ""
                file_ = target / (
                    f"{config.engine}-{Path(config.voice).stem}{speaker_id}{suffix}.{speech.format}"
                )
                file_.write_bytes(speech.audio)
                if index == 0:
                    result.sample_path = str(file_)
                else:
                    result.question_sample_path = str(file_)

        if result.phrases:
            result.wer = errors / result.phrases
            result.first_chunk_s /= result.phrases
    except Exception as exc:  # noqa: BLE001 - one broken engine must not stop the sweep
        result.error = f"{type(exc).__name__}: {exc}"

    return result


def pick_winner(
    results: list[VoiceResult], max_wer: float = 0.05
) -> tuple[VoiceResult | None, str]:
    """Drop whatever cannot be understood and, among the rest, take the one that
    starts sounding soonest.

    On a tie in waiting time, the one that takes up the least VRAM.
    """
    valid = [r for r in results if r.error is None and r.phrases > 0]
    if not valid:
        return None, "No engine managed to run."

    eligible = [r for r in valid if r.wer <= max_wer]
    if not eligible:
        best = min(valid, key=lambda r: r.wer)
        return None, (
            f"None came in under {max_wer:.0%} round-trip WER. The most intelligible was "
            f"{best.label}, at {best.wer:.1%}."
        )

    winner = min(eligible, key=lambda r: (round(r.first_chunk_s, 2), r.vram_mb))
    return winner, (
        f"{winner.label}: {winner.wer:.1%} round-trip WER and {winner.first_chunk_s:.2f}s "
        f"to the first audio. The quickest to start of the {len(eligible)} that can be "
        f"understood; {len(valid) - len(eligible)} were left out."
    )


def save(results: list[VoiceResult], path: str | Path) -> Path:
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


def load(path: str | Path) -> list[VoiceResult]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [VoiceResult(**r) for r in raw.get("results", [])]


def default_transcriber() -> Transcriber:
    """Module 2 with the chosen configuration, acting as the benchmark's ear."""
    return Transcriber(TranscriberConfig.load("config/transcriber.toml"))
