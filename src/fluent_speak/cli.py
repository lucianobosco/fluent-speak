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

import typer

app = typer.Typer(help="Transcriptor y su banco de pruebas.", no_args_is_help=True)

RESULTS = Path("data/benchmark.json")
RESULTS_VOICE = Path("data/benchmark-voz.json")
RESULTS_BRAIN = Path("data/benchmark-cerebro.json")
VOICES = Path("data/voces")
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

VOCAB_PROMPT = (
    "Charla técnica en español rioplatense con voseo (fijate, mirá, decime, andá, "
    "tenés, podés, querés, sabés, contame)."
)


@app.command()
def bench(
    samples: int = typer.Option(20, help="Muestras por combinación."),
    max_wer: float = typer.Option(0.10, help="Techo de error para dar por válida una opción."),
    only: str = typer.Option("", help="Filtra por nombre de modelo, p. ej. 'large'."),
) -> None:
    """Mide cada combinación contra las mismas muestras y guarda los resultados."""
    from fluent_speak.benchmark.dataset import load_openslr, total_duration_s
    from fluent_speak.benchmark.runner import Combo, pick_winner, run_combo, save

    if not KEY_INDEX.is_file():
        typer.secho(f"Faltan las muestras en {AUDIO}. Ver el README.", fg=typer.colors.RED)
        raise typer.Exit(1)

    samples = load_openslr(AUDIO, KEY_INDEX, limit=samples)
    combos = [Combo(*c) for c in COMBOS if not only or only in c[0]]
    typer.echo(
        f"{len(samples)} muestras ({total_duration_s(samples):.0f}s) "
        f"× {len(combos)} combinaciones\n"
    )

    results = []
    for number, combo in enumerate(combos, start=1):
        typer.secho(f"[{number}/{len(combos)}] {combo.label}", fg=typer.colors.CYAN)
        result = run_combo(combo, samples, initial_prompt=VOCAB_PROMPT)
        results.append(result)

        if result.error:
            typer.secho(f"    falló: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER {result.wer:.1%} · {result.speed_ratio:.1f}x tiempo real"
                f" · carga {result.load_s:.0f}s · {result.vram_mb} MB"
            )
        # Save on every pass: if it gets interrupted, nothing measured is lost
        save(results, RESULTS)

    winner, reason = pick_winner(results, max_wer=max_wer)
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if winner else typer.colors.YELLOW)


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
    ("piper", "data/voces/es_AR-daniela-high.onnx", 0),
    ("piper", "data/voces/es_ES-davefx-medium.onnx", 0),
    ("piper", "data/voces/es_ES-sharvard-medium.onnx", 0),  # speaker_id M
    ("piper", "data/voces/es_ES-sharvard-medium.onnx", 1),  # speaker_id F
    ("piper", "data/voces/es_ES-carlfm-x_low.onnx", 0),
    ("piper", "data/voces/es_ES-mls_9972-low.onnx", 0),
]


@app.command("bench-voice")
def bench_voice(
    max_wer: float = typer.Option(0.05, help="Techo de WER de vuelta para darla por buena."),
    only: str = typer.Option("", help="Filtra por motor, p. ej. 'piper'."),
) -> None:
    """Mide cada motor de voz: lo hace hablar y comprueba si se le entiende."""
    from fluent_speak.benchmark.voice_runner import (
        default_transcriber,
        pick_winner,
        run_voice,
        save,
    )
    from fluent_speak.voice import VoiceConfig

    typer.echo("Cargando el transcriptor, que hace de oído...")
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
            typer.secho(f"    falló: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER de vuelta {result.wer:.1%} · inglés "
                f"{result.english_ok}/{result.english_total} · primer audio "
                f"{result.first_chunk_s:.2f}s · {result.speed_ratio:.1f}x tiempo real"
                f" · {result.vram_mb} MB"
            )
            if result.english_lost:
                lost = ", ".join(sorted(set(result.english_lost)))
                typer.secho(f"    se le pierde en inglés: {lost}", fg=typer.colors.YELLOW)
        save(results, RESULTS_VOICE)

    winner, reason = pick_winner(results, max_wer=max_wer)
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if winner else typer.colors.YELLOW)
    typer.echo("\nEscuchá las muestras en la interfaz para juzgar la naturalidad.")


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
        1.0, help="Techo de mediana hasta la primera frase, en segundos."
    ),
    min_discipline: float = typer.Option(0.90, help="Suelo de disciplina de formato."),
    max_wer: float = typer.Option(0.05, help="Techo de WER de decibilidad."),
    only: str = typer.Option("", help="Filtra por modelo, p. ej. 'qwen3'."),
) -> None:
    """Mide cada modelo que razona: si contesta a tiempo y si se lo puede hablar."""
    from fluent_speak.benchmark.brain_runner import (
        default_ears_and_mouth,
        dirty_inputs,
        pick_winner,
        run_brain,
        save,
    )
    from fluent_speak.brain import BrainConfig

    typer.echo("Cargando las cajas 2 y 3, que hacen de oído y de boca...")
    ear, mouth = default_ears_and_mouth()
    ear.warm_up()
    mouth.warm_up()

    typer.echo("Preparando la entrada sucia: frases dichas y transcritas de vuelta...")
    inputs = dirty_inputs(mouth, ear)
    dirty = sum(1 for e in inputs if e["wer"] > 0)
    typer.echo(f"  {len(inputs)} entradas, {dirty} con errores de transcripción\n")

    to_measure = [m for m in MODELS_TO_MEASURE if not only or only in m]
    results = []

    for number, model in enumerate(to_measure, start=1):
        typer.secho(f"[{number}/{len(to_measure)}] {model}", fg=typer.colors.CYAN)
        result = run_brain(BrainConfig(model=model), inputs, mouth, ear)
        results.append(result)

        if result.error:
            typer.secho(f"    falló: {result.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    primera frase {result.first_sentence_median_s:.2f}s "
                f"(peor {result.first_sentence_worst_s:.2f}s) · "
                f"disciplina {result.discipline:.0%} · "
                f"decibilidad {result.speakable_wer:.1%} de WER · "
                f"{result.tokens_per_s:.0f} tok/s · {result.vram_mb} MB"
            )
            failures = {s["disciplina"] for s in result.samples if s["disciplina"]}
            if failures:
                typer.secho(
                    f"    se le va en formato: {', '.join(sorted(failures))}",
                    fg=typer.colors.YELLOW,
                )
        save(results, RESULTS_BRAIN)

    winner, reason = pick_winner(
        results,
        max_first_sentence_s=max_first_sentence,
        min_discipline=min_discipline,
        max_wer=max_wer,
    )
    typer.echo()
    typer.secho(reason, fg=typer.colors.GREEN if winner else typer.colors.YELLOW)
    typer.echo("\nLeé las respuestas en la interfaz para juzgar si dicen algo útil.")


# These only define **who** each one is: a name and a personality, with no topic
# and no agenda. What they talk about is decided by the opening line you write,
# and from there on they reason on their own — each one answering what the other
# said, or rather what the transcriber understood it said.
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
    perfiles: list[str],
    voces: list[str],
    ident: str = "",
    ear=None,
    nudge: int = 6,
    frase_final: str = "",
) -> None:
    """One conversation, whether it comes from the terminal or from a UI job.

    However many agents there are: `perfiles` and `voces` come paired, one entry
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
        Actor.build(f"Agente {i}", persona, voz, model or None, tema=opening)
        for i, (persona, voz) in enumerate(zip(perfiles, voces, strict=True), 1)
    ]
    for actor in actors:
        actor.warm_up()

    typer.secho(f"\nApertura: {opening}\n", fg=typer.colors.BRIGHT_BLACK)

    def show(turn) -> None:
        paleta = (
            typer.colors.CYAN,
            typer.colors.MAGENTA,
            typer.colors.GREEN,
            typer.colors.YELLOW,
            typer.colors.BLUE,
        )
        color = paleta[(int(turn.actor.rsplit(" ", 1)[-1]) - 1) % len(paleta)]
        typer.secho(f"[{turn.number}] {turn.actor}:", fg=color, bold=True)
        typer.echo(f"    {turn.said or '(no contestó nada)'}")
        if turn.understood and turn.wer > 0:
            typer.secho(f"    el otro oyó: {turn.understood}", fg=typer.colors.YELLOW)
        typer.secho(
            f"    pensar {turn.think_s:.2f}s · hablar {turn.speak_s:.2f}s · "
            f"escuchar {turn.listen_s:.2f}s · turno {turn.total_s:.2f}s · "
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
        stop_phrase=frase_final,
    )

    summary = summarize(recorded)
    typer.echo()
    typer.secho(
        f"{summary.turns} turnos · mediana {summary.median_turn_s:.2f}s "
        f"(peor {summary.worst_turn_s:.2f}s) · WER medio {summary.mean_wer:.1%}",
        fg=typer.colors.GREEN,
    )
    if summary.drifting:
        typer.secho(
            "Ojo: la segunda mitad se entiende peor que la primera. El error se acumula.",
            fg=typer.colors.RED,
        )


@app.command("simulate-serve")
def simulate_serve() -> None:
    """Se queda esperando encargos de la interfaz y los levanta.

    Es lo que hace que el botón "Arrancar" de la web funcione sin que la página
    cargue un solo modelo: la página encarga, este proceso trabaja.
    """
    from fluent_speak.channel import Channel

    channel = Channel()
    if not channel.available:
        typer.secho("No hay Redis. Levantalo con `docker compose up -d redis`.", fg="red")
        raise typer.Exit(1)

    # The transcriber is loaded once and reused: it costs several seconds of GPU
    # and does not depend on the conversation
    from fluent_speak.simulator import default_ear

    typer.echo("Cargando el transcriptor...")
    ear = default_ear()
    ear.warm_up()

    stale = channel.rescue_stale()
    if stale:
        typer.secho(
            f"Cerradas {len(stale)} conversaciones que quedaron a medias: " + ", ".join(stale),
            fg=typer.colors.YELLOW,
        )

    typer.secho("Esperando encargos de la interfaz...", fg=typer.colors.GREEN)
    while True:
        job = channel.take_job(timeout=10)
        if not job:
            continue
        typer.secho(f"\n==> {job.get('opening', '')[:70]}", fg=typer.colors.CYAN)
        try:
            # `personas`/`voces` come one per agent. The old `persona_a`/`voz_a`
            # pair is still read so a job queued before this change still runs.
            perfiles = job.get("personas") or [
                job.get("persona_a", PERSONA_A),
                job.get("persona_b", PERSONA_B),
            ]
            voces = job.get("voces") or [
                job.get("voz_a", "es-AR-ElenaNeural"),
                job.get("voz_b", "es-AR-TomasNeural"),
            ]
            _run_conversation(
                job["opening"],
                int(job.get("turns", 10)),
                job.get("model", ""),
                perfiles,
                voces,
                job.get("id", ""),
                ear,
                int(job.get("nudge", 6)),
                job.get("frase_final", ""),
            )
        except Exception as exc:  # noqa: BLE001 - a broken job must not take down the service
            typer.secho(f"    falló: {exc}", fg=typer.colors.RED)
            channel.finish({"error": str(exc)}, job.get("id", ""))
        else:
            # If it died before publishing anything, it cannot stay "queued"
            # forever: that is what shows up as an endless "esperando"
            ident = job.get("id", "")
            if channel.state(ident).get("state") == "queued":
                channel.finish({"error": "no llegó a arrancar"}, ident)


@app.command()
def simulate(
    opening: str = typer.Argument(
        ...,
        help="Lo que escribís vos para arrancar, como si fueras uno más. Lo único que se les da.",
    ),
    turns: int = typer.Option(20, help="Cuántos turnos en total, contando a todos."),
    model: str = typer.Option("", help="Modelo para todos. Por defecto, el de config."),
    agentes: int = typer.Option(2, min=1, max=10, help="Cuántos hablan, por turno rotatorio."),
    voz_a: str = typer.Option("es-AR-ElenaNeural", help="Voz del primero."),
    voz_b: str = typer.Option("es-AR-TomasNeural", help="Voz del segundo."),
    persona_a: str = typer.Option(PERSONA_A, help="Quién es el primero. Carácter, no guion."),
    persona_b: str = typer.Option(PERSONA_B, help="Quién es el segundo. Carácter, no guion."),
) -> None:
    """Hace conversar a varios agentes por los módulos 2, 3 y 4.

    Vos escribís la primera frase, como si fueras un agente más. De ahí en
    adelante hablan solos: el turno va rotando y cada uno le contesta al
    anterior, sin guion.

    No hay micrófono: el audio que produce uno entra directo en el oído del que
    sigue. Los turnos se publican según ocurren, así que se pueden mirar en la
    interfaz mientras la conversación todavía está pasando.

    Desde la terminal se configuran los dos primeros; del tercero en adelante se
    reparten los perfiles del catálogo. Para elegirlos uno a uno, la interfaz.
    """
    from fluent_speak.simulator import PROFILES

    typer.echo("Cargando los módulos...")
    catalogo = list(PROFILES)
    perfiles = [persona_a, persona_b][:agentes]
    voces = [voz_a, voz_b][:agentes]
    for i in range(2, agentes):
        nombre = catalogo[i % len(catalogo)]
        perfiles.append(f"Te llamás Agente {i + 1}. {PROFILES[nombre]}")
        voces.append([voz_a, voz_b][i % 2])
    _run_conversation(opening, turns, model, perfiles, voces)


@app.command()
def winner(
    max_wer: float = typer.Option(0.10, help="Techo de error para dar por válida una opción."),
) -> None:
    """Aplica la regla de decisión a los resultados ya guardados."""
    from fluent_speak.benchmark.runner import load, pick_winner

    if not RESULTS.is_file():
        typer.secho("No hay resultados todavía: ejecutá `fluent-speak bench`.", fg="red")
        raise typer.Exit(1)

    winner, reason = pick_winner(load(RESULTS), max_wer=max_wer)
    typer.secho(reason, fg=typer.colors.GREEN if winner else typer.colors.YELLOW)


@app.command()
def ui(port: int = typer.Option(8501, help="Puerto.")) -> None:
    """Abre la interfaz en el navegador."""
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
