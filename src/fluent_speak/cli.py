"""fluent-speak command line.

fluent-speak bench        measures every transcription combination
fluent-speak bench-voice  measures the voice engines
fluent-speak bench-brain  measures the models that reason
fluent-speak simulate     two agents talking to each other
fluent-speak winner       applies the decision rule to what has been measured
fluent-speak ui           opens the benchmark in the browser
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import typer

if TYPE_CHECKING:
    from fluent_speak.simulator import Turn
    from fluent_speak.transcriber import Transcriber

app = typer.Typer(help="A voice assistant and its test bench.", no_args_is_help=True)

RESULTS = Path("data/benchmark.json")
RESULTS_VOICE = Path("data/benchmark-voice.json")
RESULTS_BRAIN = Path("data/benchmark-brain.json")
VOICES = Path("data/voices")
AUDIO = Path("data/es_ar_male")
KEY_INDEX = Path("data/line_index_male.tsv")

# Everything that fits in 16 GB, from cheapest to most expensive. They run one at a time.
COMBOS = [
    ("tiny", "cuda", "float16"),
    ("base", "cuda", "float16"),
    ("small", "cuda", "float16"),
    ("medium", "cuda", "float16"),
    ("large-v3-turbo", "cuda", "float16"),
    ("large-v3", "cuda", "float16"),
    ("small", "cuda", "int8_float16"),
    ("medium", "cuda", "int8_float16"),
    ("large-v3-turbo", "cuda", "int8_float16"),
    ("tiny", "cpu", "int8"),
    ("base", "cpu", "int8"),
    ("small", "cpu", "int8"),
]

# Spoken material: this is handed to Whisper as its initial prompt, so it has to be
# written the way the speakers actually talk. See AGENTS.md on what stays Spanish.
VOCAB_PROMPT = (
    "Charla técnica en español rioplatense con voseo (fijate, mirá, decime, andá, "
    "tenés, podés, querés, sabés, contame)."
)


@app.command()
def bench(
    samples: int = typer.Option(20, help="Samples per combination."),
    max_wer: float = typer.Option(0.10, help="Error ceiling for an option to count as usable."),
    only: str = typer.Option("", help="Filter by model name, e.g. 'large'."),
) -> None:
    """Measures every combination against the same samples and saves the results."""
    from fluent_speak.benchmark.dataset import load_openslr, total_duration_s
    from fluent_speak.benchmark.runner import Combo, pick_winner, run_combo, save

    if not KEY_INDEX.is_file():
        typer.secho(f"No samples in {AUDIO}. See the README.", fg=typer.colors.RED)
        raise typer.Exit(1)

    phrases = load_openslr(AUDIO, KEY_INDEX, limit=samples)
    combos = [Combo(*c) for c in COMBOS if not only or only in c[0]]
    typer.echo(
        f"{len(phrases)} samples ({total_duration_s(phrases):.0f}s) × {len(combos)} combinations\n"
    )

    results = []
    for number, combo in enumerate(combos, start=1):
        typer.secho(f"[{number}/{len(combos)}] {combo.label}", fg=typer.colors.CYAN)
        result = run_combo(combo, phrases, initial_prompt=VOCAB_PROMPT)
        results.append(result)

        if result.error:
            typer.secho(f"    failed: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER {result.wer:.1%} · {result.speed_ratio:.1f}x realtime"
                f" · load {result.load_s:.0f}s · {result.vram_mb} MB"
            )
        # Save on every pass: if it gets interrupted, nothing measured is lost
        save(results, RESULTS)

    won, reason = pick_winner(results, max_wer=max_wer)
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if won else typer.colors.YELLOW)


# Every voice from the three nearby-accent locales: es-AR, es-UY and es-ES.
# Nothing cloned: whole voices are compared, exactly as each engine ships them.
# (engine, voice, speaker_id). The speaker_id only matters for the Piper voices
# that carry more than one inside the same file.
VOICES_TO_MEASURE = [
    # edge-tts: the seven that exist in those three locales
    ("edge", "es-AR-TomasNeural", 0),
    ("edge", "es-AR-ElenaNeural", 0),
    ("edge", "es-UY-MateoNeural", 0),
    ("edge", "es-UY-ValentinaNeural", 0),
    ("edge", "es-ES-AlvaroNeural", 0),
    ("edge", "es-ES-ElviraNeural", 0),
    ("edge", "es-ES-XimenaNeural", 0),
    # Piper: the trained Rioplatense one and the published Castilian ones
    ("piper", "data/voices/es_AR-daniela-high.onnx", 0),
    ("piper", "data/voices/es_ES-davefx-medium.onnx", 0),
    ("piper", "data/voices/es_ES-sharvard-medium.onnx", 0),  # speaker_id M
    ("piper", "data/voices/es_ES-sharvard-medium.onnx", 1),  # speaker_id F
    ("piper", "data/voices/es_ES-carlfm-x_low.onnx", 0),
    ("piper", "data/voices/es_ES-mls_9972-low.onnx", 0),
]


@app.command("bench-voice")
def bench_voice(
    max_wer: float = typer.Option(0.05, help="Ceiling on the round-trip WER to pass."),
    only: str = typer.Option("", help="Filter by engine, e.g. 'piper'."),
) -> None:
    """Measures every voice engine: makes it speak and checks it can be understood."""
    from fluent_speak.benchmark.voice_runner import (
        default_transcriber,
        pick_winner,
        run_voice,
        save,
    )
    from fluent_speak.voice import VoiceConfig

    typer.echo("Loading the transcriber, which plays the ear...")
    ear = default_transcriber()
    ear.warm_up()

    to_measure = [(m, v, s) for m, v, s in VOICES_TO_MEASURE if not only or only in m]
    results = []

    for number, (engine, voice, speaker_id) in enumerate(to_measure, start=1):
        name = Path(voice).stem + (f"#{speaker_id}" if speaker_id else "")
        typer.secho(f"[{number}/{len(to_measure)}] {engine} · {name}", fg=typer.colors.CYAN)
        result = run_voice(VoiceConfig(engine=engine, voice=voice, speaker=speaker_id), ear)
        results.append(result)

        if result.error:
            typer.secho(f"    failed: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    round-trip WER {result.wer:.1%} · English "
                f"{result.english_ok}/{result.english_total} · first audio "
                f"{result.first_chunk_s:.2f}s · {result.speed_ratio:.1f}x realtime"
                f" · {result.vram_mb} MB"
            )
            if result.english_lost:
                lost = ", ".join(sorted(set(result.english_lost)))
                typer.secho(f"    loses these English words: {lost}", fg=typer.colors.YELLOW)
        save(results, RESULTS_VOICE)

    won, reason = pick_winner(results, max_wer=max_wer)
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if won else typer.colors.YELLOW)
    typer.echo("\nListen to the samples in the interface to judge how natural they sound.")


# Everything that fits in 16 GB alongside the transcriber, from smallest to largest.
# Left out, for size: qwen3.6 (starts at 27B, 17 GB), qwen3-next (50 GB),
# gemma4:31b (20 GB) and mistral-small3.2 (nothing below 13 GB).
MODELS_TO_MEASURE = [
    # Qwen family
    "qwen3.5:0.8b",
    "qwen3.5:2b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "qwen3:4b",
    "qwen3:8b",
    "qwen3:14b",
    "qwen2.5:7b-instruct",
    # Gemma family
    "gemma3:4b",
    "gemma3:12b",
    "gemma4:e2b-it-qat",
    "gemma4:e4b-it-qat",
    "gemma4:12b-it-qat",
    # The rest. The last two are here because they are multilingual: aya is
    # trained for that and OpenEuroLLM-Spanish is trained for Spanish outright.
    "llama3.1:8b",
    "phi4-mini",
    "aya-expanse:8b",
    "jobautomation/OpenEuroLLM-Spanish",
]


@app.command("bench-brain")
def bench_brain(
    max_first_sentence: float = typer.Option(
        1.0, help="Ceiling on the median time to the first sentence, in seconds."
    ),
    min_discipline: float = typer.Option(0.90, help="Floor on format discipline."),
    max_wer: float = typer.Option(0.05, help="Ceiling on the speakability WER."),
    only: str = typer.Option("", help="Filter by model, e.g. 'qwen3'."),
) -> None:
    """Measures every reasoning model: whether it answers in time and can be spoken."""
    from fluent_speak.benchmark.brain_runner import (
        default_ears_and_mouth,
        dirty_inputs,
        pick_winner,
        run_brain,
        save,
    )
    from fluent_speak.brain import BrainConfig

    typer.echo("Loading modules 2 and 3, which play the ear and the mouth...")
    ear, mouth = default_ears_and_mouth()
    ear.warm_up()
    mouth.warm_up()

    typer.echo("Preparing the dirty input: phrases spoken and transcribed back...")
    inputs = dirty_inputs(mouth, ear)
    dirty = sum(1 for e in inputs if e["wer"] > 0)
    typer.echo(f"  {len(inputs)} inputs, {dirty} carrying transcription errors\n")

    to_measure = [m for m in MODELS_TO_MEASURE if not only or only in m]
    results = []

    for number, model in enumerate(to_measure, start=1):
        typer.secho(f"[{number}/{len(to_measure)}] {model}", fg=typer.colors.CYAN)
        result = run_brain(BrainConfig(model=model), inputs, mouth, ear)
        results.append(result)

        if result.error:
            typer.secho(f"    failed: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    first sentence {result.first_sentence_median_s:.2f}s "
                f"(worst {result.first_sentence_worst_s:.2f}s) · "
                f"discipline {result.discipline:.0%} · "
                f"speakability {result.speakable_wer:.1%} WER · "
                f"{result.tokens_per_s:.0f} tok/s · {result.vram_mb} MB"
            )
            failures = {s["discipline"] for s in result.samples if s["discipline"]}
            if failures:
                typer.secho(
                    f"    breaks format: {', '.join(sorted(failures))}",
                    fg=typer.colors.YELLOW,
                )
        save(results, RESULTS_BRAIN)

    won, reason = pick_winner(
        results,
        max_first_sentence_s=max_first_sentence,
        min_discipline=min_discipline,
        max_wer=max_wer,
    )
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if won else typer.colors.YELLOW)
    typer.echo("\nRead the replies in the interface to judge whether they say anything useful.")


# These only define **who** each one is: a name and a personality, with no topic
# and no agenda. What they talk about is decided by the opening line you write,
# and from there on they reason on their own — each one answering what the other
# said, or rather what the transcriber understood it said.
#
# Spoken material, and so Spanish: this text goes into the system prompt of a model
# that has to answer in Rioplatense Spanish.
PERSONA_A = (
    "Te llamás Agente 1. Sos concreto y te gusta entender el por qué de las cosas "
    "antes de aceptar una propuesta."
)
PERSONA_B = (
    "Te llamás Agente 2. Sos práctico, tirás a resolver rápido y a veces te olvidás "
    "de explicar el motivo."
)


def _run_conversation(
    opening: str,
    turns: int,
    model: str,
    personas: list[str],
    voices: list[str],
    ident: str = "",
    ear: Transcriber | None = None,
    nudge: int = 6,
    stop_phrase: str = "",
) -> None:
    """One conversation, whether it comes from the terminal or from a UI job.

    However many agents there are: `personas` and `voices` come paired, one entry
    per agent, and the turn goes round the table in that order.
    """
    from fluent_speak.simulator import Actor, default_ear, run, summarize

    if ear is None:
        ear = default_ear()
        ear.warm_up()

    actors = [
        # The opening travels into the system prompt as the topic: as a plain
        # first message it only reached the first agent, and nothing after that
        # said what the conversation was supposed to be about.
        #
        # The name stays Spanish because the personas introduce themselves with it
        # ("Te llamás Agente 1") and the agents call each other by it out loud.
        Actor.build(f"Agente {i}", persona, voice, model or None, topic=opening)
        for i, (persona, voice) in enumerate(zip(personas, voices, strict=True), 1)
    ]
    for actor in actors:
        actor.warm_up()

    typer.secho(f"\nOpening: {opening}\n", fg=typer.colors.BRIGHT_BLACK)

    def show(turn: Turn) -> None:
        palette = (
            typer.colors.CYAN,
            typer.colors.MAGENTA,
            typer.colors.GREEN,
            typer.colors.YELLOW,
            typer.colors.BLUE,
        )
        color = palette[(int(turn.actor.rsplit(" ", 1)[-1]) - 1) % len(palette)]
        typer.secho(f"[{turn.number}] {turn.actor}:", fg=color, bold=True)
        typer.echo(f"    {turn.said or '(answered nothing)'}")
        if turn.understood and turn.wer > 0:
            typer.secho(f"    the other one heard: {turn.understood}", fg=typer.colors.YELLOW)
        typer.secho(
            f"    think {turn.think_s:.2f}s · speak {turn.speak_s:.2f}s · "
            f"listen {turn.listen_s:.2f}s · turn {turn.total_s:.2f}s · "
            f"WER {turn.wer:.1%}",
            fg=typer.colors.BRIGHT_BLACK,
        )

    recorded = run(
        actors,
        ear,
        opening=opening,
        turns=turns,
        on_turn=show,
        ident=ident,
        nudge_every=nudge,
        stop_phrase=stop_phrase,
    )

    summary = summarize(recorded)
    typer.echo()
    typer.secho(
        f"{summary.turns} turns · median {summary.median_turn_s:.2f}s "
        f"(worst {summary.worst_turn_s:.2f}s) · mean WER {summary.mean_wer:.1%}",
        fg=typer.colors.GREEN,
    )
    if summary.drifting:
        typer.secho(
            "Careful: the second half is understood worse than the first. The error compounds.",
            fg=typer.colors.RED,
        )


@app.command("simulate-serve")
def simulate_serve() -> None:
    """Waits for jobs from the interface and runs them.

    This is what lets the Start button on the page work without the page loading a
    single model: the page orders, this process does the work.
    """
    from fluent_speak.channel import Channel

    channel = Channel()
    if not channel.available:
        typer.secho("No Redis. Bring it up with `docker compose up -d redis`.", fg="red")
        raise typer.Exit(1)

    # The transcriber is loaded once and reused: it costs several seconds of GPU
    # and does not depend on the conversation
    from fluent_speak.simulator import default_ear

    typer.echo("Loading the transcriber...")
    ear = default_ear()
    ear.warm_up()

    stale = channel.rescue_stale()
    if stale:
        typer.secho(
            f"Closed {len(stale)} conversations left half-done: " + ", ".join(stale),
            fg=typer.colors.YELLOW,
        )

    typer.secho("Waiting for jobs from the interface...", fg=typer.colors.GREEN)
    while True:
        job = channel.take_job(timeout=10)
        if not job:
            continue
        typer.secho(f"\n==> {job.get('opening', '')[:70]}", fg=typer.colors.CYAN)
        try:
            _run_conversation(
                job["opening"],
                int(job.get("turns", 10)),
                job.get("model", ""),
                job.get("personas") or [PERSONA_A, PERSONA_B],
                job.get("voices") or ["es-AR-ElenaNeural", "es-AR-TomasNeural"],
                job.get("id", ""),
                ear,
                int(job.get("nudge", 6)),
                job.get("stop_phrase", ""),
            )
        except Exception as exc:  # noqa: BLE001 - a broken job must not take down the service
            typer.secho(f"    failed: {exc}", fg=typer.colors.RED)
            channel.finish({"error": str(exc)}, job.get("id", ""))
        else:
            # If it died before publishing anything, it cannot stay "queued"
            # forever: that is what shows up as an endless "waiting"
            ident = job.get("id", "")
            if channel.state(ident).get("state") == "queued":
                channel.finish({"error": "never got started"}, ident)


@app.command()
def simulate(
    opening: str = typer.Argument(
        ...,
        help="What you write to get them going, as if you were one of them. All they are given.",
    ),
    turns: int = typer.Option(20, help="How many turns in total, counting everyone."),
    model: str = typer.Option("", help="One model for everyone. Defaults to the configured one."),
    agents: int = typer.Option(2, min=1, max=10, help="How many speak, in a rotating turn."),
    voice_a: str = typer.Option("es-AR-ElenaNeural", help="Voice of the first one."),
    voice_b: str = typer.Option("es-AR-TomasNeural", help="Voice of the second one."),
    persona_a: str = typer.Option(PERSONA_A, help="Who the first one is. Character, not script."),
    persona_b: str = typer.Option(PERSONA_B, help="Who the second one is. Character, not script."),
) -> None:
    """Makes several agents talk to each other through modules 2, 3 and 4.

    You write the first line, as if you were one more agent. From there on they
    talk on their own: the turn rotates and each one answers the previous one,
    with no script.

    There is no microphone: the audio one produces goes straight into the ear of
    the next. Turns are published as they happen, so they can be watched in the
    interface while the conversation is still going on.

    From the terminal you configure the first two; from the third onwards the
    profiles of the catalogue are handed out. To choose them one by one, use the
    interface.
    """
    from fluent_speak.simulator import PROFILES

    typer.echo("Loading the modules...")
    catalogue = list(PROFILES)
    personas = [persona_a, persona_b][:agents]
    voices = [voice_a, voice_b][:agents]
    for i in range(2, agents):
        name = catalogue[i % len(catalogue)]
        personas.append(f"Te llamás Agente {i + 1}. {PROFILES[name]}")
        voices.append([voice_a, voice_b][i % 2])
    _run_conversation(opening, turns, model, personas, voices)


@app.command()
def winner(
    max_wer: float = typer.Option(0.10, help="Error ceiling for an option to count as usable."),
) -> None:
    """Applies the decision rule to the results already saved."""
    from fluent_speak.benchmark.runner import load, pick_winner

    if not RESULTS.is_file():
        typer.secho("No results yet: run `fluent-speak bench`.", fg="red")
        raise typer.Exit(1)

    won, reason = pick_winner(load(RESULTS), max_wer=max_wer)
    typer.secho(reason, fg=typer.colors.GREEN if won else typer.colors.YELLOW)


@app.command()
def ui(port: int = typer.Option(8501, help="Port.")) -> None:
    """Opens the interface in the browser."""
    page = Path(__file__).parent / "ui" / "app.py"
    raise typer.Exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(page), "--server.port", str(port)]
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
