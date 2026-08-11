"""Benchmark for module 4.

What makes a conversation flow is not the quality of the reply — there is no
metric for that — but three things that can actually be measured:

1. **When speaking can start.** Not the first token: module 3 needs a whole
   sentence. That is the number that rules.
2. **Whether the reply can be pronounced.** A bulleted list or a code block is
   useless read out loud, however good its content is.
3. **Whether it survives the round trip.** The reply is synthesized with module 3
   and transcribed back with module 2: a model that answers with identifiers in
   code scores a terrible WER even when the text itself is fine.

The input is not clean text: it is sentences pushed through module 3 and
transcribed with module 2, carrying whatever errors that leaves behind. That is
what the model will really be handed.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any

from fluent_speak.benchmark.wer import word_error_rate
from fluent_speak.brain import Brain, BrainConfig, is_speakable
from fluent_speak.transcriber import Transcriber, TranscriberConfig
from fluent_speak.voice import Voice, VoiceConfig

# What the brain will be told. A mix of technical questions, ambiguities and one
# deliberately garbled sentence, because the transcriber will hand over all sorts
# of things and the model has to take it without derailing.
# Sixteen and not eight: format discipline is a ratio, and with eight turns each
# badly shaped reply is worth twelve points. Across two consecutive runs that
# moved a model from 88% to 100% without anything having changed.
PHRASES = [
    "¿Me explicás qué es una lista por comprensión en Python?",
    "Se me cayó el deploy y no sé por dónde empezar a mirar.",
    "¿Conviene meter un índice en esa tabla o es peor el remedio?",
    "Contame en dos frases qué hace un pull request.",
    "El test pasa en local pero falla en el pipeline, ¿qué mirarías?",
    "¿Cuál es la diferencia entre una lista y una tupla?",
    "No entiendo el error, dice que el bucket no existe pero yo lo veo.",
    "Dale, y si en vez de tocar la caché arreglamos la consulta.",
    "¿Por qué me conviene usar un entorno virtual y no instalar todo global?",
    "Tengo una función de doscientas líneas, ¿la parto o la dejo?",
    "Explicame para qué sirve un índice compuesto.",
    "Me pidieron que documente la API, ¿por dónde arranco?",
    "¿Qué diferencia hay entre autenticar y autorizar?",
    "El contenedor levanta pero la aplicación no responde en el puerto.",
    "Contame qué es una condición de carrera con un ejemplo corto.",
    "¿Vale la pena migrar a la versión nueva ahora o espero?",
]

DIRTY_INPUTS_CACHE = Path("data/dirty-inputs.json")


@dataclass
class BrainResult:
    """What came out of measuring one model."""

    model: str
    engine: str = "ollama"
    first_sentence_median_s: float = 0.0
    first_sentence_worst_s: float = 0.0
    tokens_per_s: float = 0.0
    vram_mb: int = 0
    discipline: float = 0.0
    speakable_wer: float = 0.0
    turns: int = 0
    load_s: float = 0.0
    error: str | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.model


def dirty_inputs(
    voice: Voice,
    transcriber: Transcriber,
    *,
    phrases: list[str] | None = None,
    cache: Path | None = DIRTY_INPUTS_CACHE,
) -> list[dict[str, Any]]:
    """Build the dirty input: sentence → module 3 → module 2 → whatever comes out.

    It is stored on disk because it does not depend on the model being measured,
    and because comparing models over different inputs would compare nothing.
    """
    if cache and cache.is_file():
        cached: list[dict[str, Any]] = json.loads(cache.read_text(encoding="utf-8"))
        return cached

    phrases = phrases or PHRASES
    inputs = []
    for phrase in phrases:
        speech = asyncio.run(voice.say(phrase))
        ear = asyncio.run(transcriber.transcribe(speech.audio))
        inputs.append(
            {
                "said": phrase,
                "understood": ear.text.strip(),
                "wer": round(word_error_rate(phrase, ear.text).wer, 4),
            }
        )

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(inputs, ensure_ascii=False, indent=2), encoding="utf-8")
    return inputs


def run_brain(
    config: BrainConfig,
    inputs: list[dict[str, Any]],
    voice: Voice,
    transcriber: Transcriber,
) -> BrainResult:
    """Measure one model: make it converse and check that it can be talked to.

    Every input is a fresh turn, with no history carried over: what is measured
    is the model, not how well it holds up in a long conversation.
    """
    import time

    result = BrainResult(model=config.model, engine=config.engine)

    try:
        brain = Brain(config)
        started = time.monotonic()
        brain.warm_up()
        result.load_s = time.monotonic() - started
        result.vram_mb = _engine_vram(brain)

        first_sentences: list[float] = []
        disciplined = 0
        wers: list[float] = []

        for entry in inputs:
            brain.forget()
            reply = asyncio.run(brain.think(entry["understood"]))

            ok, reasons = is_speakable(reply.text)
            disciplined += int(ok)
            first_sentences.append(reply.first_sentence_s)

            # Speakability: the reply goes out through module 3 and comes back through module 2
            returned = ""
            wer = 0.0
            if reply.text.strip():
                speech = asyncio.run(voice.say(reply.text))
                returned = asyncio.run(transcriber.transcribe(speech.audio)).text
                wer = word_error_rate(reply.text, returned).wer
                wers.append(wer)

            result.turns += 1
            result.samples.append(
                {
                    "input": entry["understood"],
                    "reply": reply.text,
                    "first_sentence_s": round(reply.first_sentence_s, 3),
                    "tokens_per_s": round(reply.tokens_per_s, 1),
                    "discipline": "" if ok else ", ".join(reasons),
                    "speakable_wer": round(wer, 4),
                    "understood_back": returned.strip(),
                }
            )

        if result.turns:
            result.first_sentence_median_s = median(first_sentences)
            result.first_sentence_worst_s = max(first_sentences)
            result.discipline = disciplined / result.turns
            result.speakable_wer = sum(wers) / len(wers) if wers else 0.0
            result.tokens_per_s = brain.diagnostics.tokens_per_s
    except Exception as exc:  # noqa: BLE001 - one broken model must not stop the sweep
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        _unload(config)

    return result


def _unload(config: BrainConfig) -> None:
    """Take the model out of the GPU once we are done with it.

    Without this the next one starts on a half-occupied card and measures worse
    than it really is, which is exactly what happened the first time around.
    """
    from fluent_speak.brain.engines import build

    engine = build(config)
    unload_fn = getattr(engine, "unload", None)
    if callable(unload_fn):
        unload_fn()


def _engine_vram(brain: Brain) -> int:
    """VRAM is reported by Ollama, which knows what it has loaded; nvidia-smi
    would also count the transcriber, which sits on the same GPU."""
    engine = brain._engine
    read_vram = getattr(engine, "vram_mb", None)
    return read_vram() if callable(read_vram) else 0


def pick_winner(
    results: list[BrainResult],
    *,
    max_first_sentence_s: float = 1.0,
    min_discipline: float = 0.90,
    max_wer: float = 0.05,
) -> tuple[BrainResult | None, str]:
    """Three hard filters and, among what is left, the fastest one to start talking.

    On a tie in waiting time, the one that takes up the least VRAM.
    """
    valid = [r for r in results if r.error is None and r.turns > 0]
    if not valid:
        return None, "No model managed to run."

    eligible = [
        r
        for r in valid
        if r.first_sentence_median_s <= max_first_sentence_s
        and r.discipline >= min_discipline
        and r.speakable_wer <= max_wer
    ]
    if not eligible:
        return None, _why_none_qualified(valid, max_first_sentence_s, min_discipline, max_wer)

    winner = min(eligible, key=lambda r: (round(r.first_sentence_median_s, 2), r.vram_mb))
    return winner, (
        f"{winner.label}: {winner.first_sentence_median_s:.2f}s to the first sentence, "
        f"{winner.discipline:.0%} format discipline and {winner.speakable_wer:.1%} speakability "
        f"WER. The quickest to start speaking of the {len(eligible)} that pass all three "
        f"filters; {len(valid) - len(eligible)} were left out."
    )


def _why_none_qualified(
    valid: list[BrainResult], max_s: float, min_disc: float, max_wer: float
) -> str:
    """When nobody qualifies, spell out what each one failed at."""
    parts = []
    for r in sorted(valid, key=lambda r: r.first_sentence_median_s):
        failures = []
        if r.first_sentence_median_s > max_s:
            failures.append(f"{r.first_sentence_median_s:.2f}s")
        if r.discipline < min_disc:
            failures.append(f"{r.discipline:.0%} discipline")
        if r.speakable_wer > max_wer:
            failures.append(f"{r.speakable_wer:.1%} WER")
        parts.append(f"{r.label} ({', '.join(failures)})")
    return (
        f"None passes all three filters ({max_s:.1f}s, {min_disc:.0%} discipline, "
        f"{max_wer:.0%} WER). Where each one fails: " + "; ".join(parts) + "."
    )


def save(results: list[BrainResult], path: str | Path) -> Path:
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


def load(path: str | Path) -> list[BrainResult]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [BrainResult(**r) for r in raw.get("results", [])]


def default_ears_and_mouth() -> tuple[Transcriber, Voice]:
    """Modules 2 and 3 with their chosen configuration, acting as ear and mouth."""
    return (
        Transcriber(TranscriberConfig.load("config/transcriber.toml")),
        Voice(VoiceConfig.load("config/voice.toml")),
    )
