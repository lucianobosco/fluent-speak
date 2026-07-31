"""CLI de fluent-speak.

fluent-speak bench        mide todas las combinaciones de transcripción
fluent-speak bench-voice  mide los motores de voz
fluent-speak bench-brain  mide los modelos que razonan
fluent-speak simulate     dos agentes conversando entre ellos
fluent-speak winner       aplica la regla de decisión a lo ya medido
fluent-speak ui           abre el benchmark en el navegador
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer

app = typer.Typer(help="Transcriptor y su banco de pruebas.", no_args_is_help=True)

RESULTADOS = Path("data/benchmark.json")
RESULTADOS_VOZ = Path("data/benchmark-voz.json")
RESULTADOS_CEREBRO = Path("data/benchmark-cerebro.json")
VOCES = Path("data/voces")
AUDIO = Path("data/es_ar_male")
INDICE = Path("data/line_index_male.tsv")

# Todo lo que entra en 16 GB, de menor a mayor coste. Se ejecutan de una en una.
COMBINACIONES = [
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

PROMPT = (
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

    if not INDICE.is_file():
        typer.secho(f"Faltan las muestras en {AUDIO}. Ver el README.", fg=typer.colors.RED)
        raise typer.Exit(1)

    muestras = load_openslr(AUDIO, INDICE, limit=samples)
    combos = [Combo(*c) for c in COMBINACIONES if not only or only in c[0]]
    typer.echo(
        f"{len(muestras)} muestras ({total_duration_s(muestras):.0f}s) "
        f"× {len(combos)} combinaciones\n"
    )

    resultados = []
    for numero, combo in enumerate(combos, start=1):
        typer.secho(f"[{numero}/{len(combos)}] {combo.label}", fg=typer.colors.CYAN)
        resultado = run_combo(combo, muestras, initial_prompt=PROMPT)
        resultados.append(resultado)

        if resultado.error:
            typer.secho(f"    falló: {resultado.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER {resultado.wer:.1%} · {resultado.speed_ratio:.1f}x tiempo real"
                f" · carga {resultado.load_s:.0f}s · {resultado.vram_mb} MB"
            )
        # Guardar en cada vuelta: si se corta, no se pierde lo medido
        save(resultados, RESULTADOS)

    ganador, motivo = pick_winner(resultados, max_wer=max_wer)
    typer.echo()
    typer.secho(motivo, fg=typer.colors.GREEN if ganador else typer.colors.YELLOW)


# Todas las voces de los tres locales de acento cercano: es-AR, es-UY y es-ES.
# Nada clonado: se comparan voces enteras, tal como las publica cada motor.
# (motor, voz, locutor). El locutor solo cuenta en las voces de Piper que traen
# más de uno dentro del mismo fichero.
VOCES_A_MEDIR = [
    # edge-tts: las siete que existen en esos tres locales
    ("edge", "es-AR-TomasNeural", 0),
    ("edge", "es-AR-ElenaNeural", 0),
    ("edge", "es-UY-MateoNeural", 0),
    ("edge", "es-UY-ValentinaNeural", 0),
    ("edge", "es-ES-AlvaroNeural", 0),
    ("edge", "es-ES-ElviraNeural", 0),
    ("edge", "es-ES-XimenaNeural", 0),
    # Piper: la rioplatense entrenada y las castellanas publicadas
    ("piper", "data/voces/es_AR-daniela-high.onnx", 0),
    ("piper", "data/voces/es_ES-davefx-medium.onnx", 0),
    ("piper", "data/voces/es_ES-sharvard-medium.onnx", 0),  # locutor M
    ("piper", "data/voces/es_ES-sharvard-medium.onnx", 1),  # locutor F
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
    oido = default_transcriber()
    oido.warm_up()

    a_medir = [(m, v, s) for m, v, s in VOCES_A_MEDIR if not only or only in m]
    resultados = []

    for numero, (motor, voz, locutor) in enumerate(a_medir, start=1):
        nombre = Path(voz).stem + (f"#{locutor}" if locutor else "")
        typer.secho(f"[{numero}/{len(a_medir)}] {motor} · {nombre}", fg=typer.colors.CYAN)
        resultado = run_voice(VoiceConfig(engine=motor, voice=voz, speaker=locutor), oido)
        resultados.append(resultado)

        if resultado.error:
            typer.secho(f"    falló: {resultado.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER de vuelta {resultado.wer:.1%} · inglés "
                f"{resultado.english_ok}/{resultado.english_total} · primer audio "
                f"{resultado.first_chunk_s:.2f}s · {resultado.speed_ratio:.1f}x tiempo real"
                f" · {resultado.vram_mb} MB"
            )
            if resultado.english_lost:
                perdidos = ", ".join(sorted(set(resultado.english_lost)))
                typer.secho(f"    se le pierde en inglés: {perdidos}", fg=typer.colors.YELLOW)
        save(resultados, RESULTADOS_VOZ)

    ganador, motivo = pick_winner(resultados, max_wer=max_wer)
    typer.echo()
    typer.secho(motivo, fg=typer.colors.GREEN if ganador else typer.colors.YELLOW)
    typer.echo("\nEscuchá las muestras en la interfaz para juzgar la naturalidad.")


# Todo lo que entra en 16 GB junto con el transcriptor, de menor a mayor.
# Fuera quedan, por tamaño: qwen3.6 (empieza en 27B, 17 GB), qwen3-next (50 GB),
# gemma4:31b (20 GB) y mistral-small3.2 (nada por debajo de 13 GB).
MODELOS_A_MEDIR = [
    # Familia Qwen
    "qwen3.5:0.8b",
    "qwen3.5:2b",
    "qwen3.5:4b",
    "qwen3.5:9b",
    "qwen3:4b",
    "qwen3:8b",
    "qwen3:14b",
    "qwen2.5:7b-instruct",
    # Familia Gemma
    "gemma3:4b",
    "gemma3:12b",
    "gemma4:e2b-it-qat",
    "gemma4:e4b-it-qat",
    "gemma4:12b-it-qat",
    # Los demás. Los dos últimos entran por multilingües: aya está entrenado
    # para eso y OpenEuroLLM-Spanish, directamente para castellano.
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
    oido, boca = default_ears_and_mouth()
    oido.warm_up()
    boca.warm_up()

    typer.echo("Preparando la entrada sucia: frases dichas y transcritas de vuelta...")
    entradas = dirty_inputs(boca, oido)
    sucias = sum(1 for e in entradas if e["wer"] > 0)
    typer.echo(f"  {len(entradas)} entradas, {sucias} con errores de transcripción\n")

    a_medir = [m for m in MODELOS_A_MEDIR if not only or only in m]
    resultados = []

    for numero, modelo in enumerate(a_medir, start=1):
        typer.secho(f"[{numero}/{len(a_medir)}] {modelo}", fg=typer.colors.CYAN)
        resultado = run_brain(BrainConfig(model=modelo), entradas, boca, oido)
        resultados.append(resultado)

        if resultado.error:
            typer.secho(f"    falló: {resultado.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    primera frase {resultado.first_sentence_median_s:.2f}s "
                f"(peor {resultado.first_sentence_worst_s:.2f}s) · "
                f"disciplina {resultado.discipline:.0%} · "
                f"decibilidad {resultado.speakable_wer:.1%} de WER · "
                f"{resultado.tokens_per_s:.0f} tok/s · {resultado.vram_mb} MB"
            )
            fallos = {s["disciplina"] for s in resultado.samples if s["disciplina"]}
            if fallos:
                typer.secho(
                    f"    se le va en formato: {', '.join(sorted(fallos))}",
                    fg=typer.colors.YELLOW,
                )
        save(resultados, RESULTADOS_CEREBRO)

    ganador, motivo = pick_winner(
        resultados,
        max_first_sentence_s=max_first_sentence,
        min_discipline=min_discipline,
        max_wer=max_wer,
    )
    typer.echo()
    typer.secho(motivo, fg=typer.colors.GREEN if ganador else typer.colors.YELLOW)
    typer.echo("\nLeé las respuestas en la interfaz para juzgar si dicen algo útil.")


# Solo definen **quién** es cada uno: un nombre y un carácter, sin tema ni
# agenda. De qué hablan lo decide la apertura que escribís vos, y a partir de
# ahí razonan por su cuenta —cada uno contestando a lo que el otro dijo, o mejor
# dicho a lo que el transcriptor entendió que dijo.
PERSONA_A = (
    "Te llamás Ana. Sos concreta y te gusta entender el por qué de las cosas "
    "antes de aceptar una propuesta."
)
PERSONA_B = (
    "Te llamás Beto. Sos práctico, tirás a resolver rápido y a veces te olvidás "
    "de explicar el motivo."
)


def _correr_conversacion(
    apertura: str,
    turnos: int,
    modelo: str,
    voz_a: str,
    voz_b: str,
    persona_a: str,
    persona_b: str,
    ident: str = "",
    oido=None,
    empujon: int = 6,
    frase_final: str = "",
) -> None:
    """Una conversación, venga de la terminal o de un encargo de la interfaz."""
    from fluent_speak.simulator import Actor, default_ear, run, summarize

    if oido is None:
        oido = default_ear()
        oido.warm_up()

    a = Actor.build("Ana", persona_a, voz_a, modelo or None)
    b = Actor.build("Beto", persona_b, voz_b, modelo or None)
    a.warm_up()
    b.warm_up()

    typer.secho(f"\nApertura: {apertura}\n", fg=typer.colors.BRIGHT_BLACK)

    def mostrar(turno) -> None:
        color = typer.colors.CYAN if turno.actor == "Ana" else typer.colors.MAGENTA
        typer.secho(f"[{turno.numero}] {turno.actor}:", fg=color, bold=True)
        typer.echo(f"    {turno.dicho or '(no contestó nada)'}")
        if turno.entendido and turno.wer > 0:
            typer.secho(f"    el otro oyó: {turno.entendido}", fg=typer.colors.YELLOW)
        typer.secho(
            f"    pensar {turno.pensar_s:.2f}s · hablar {turno.hablar_s:.2f}s · "
            f"escuchar {turno.escuchar_s:.2f}s · turno {turno.total_s:.2f}s · "
            f"WER {turno.wer:.1%}",
            fg=typer.colors.BRIGHT_BLACK,
        )

    dados = run(
        a,
        b,
        oido,
        opening=apertura,
        turns=turnos,
        on_turn=mostrar,
        ident=ident,
        nudge_every=empujon,
        stop_phrase=frase_final,
    )

    resumen = summarize(dados)
    typer.echo()
    typer.secho(
        f"{resumen.turns} turnos · mediana {resumen.median_turn_s:.2f}s "
        f"(peor {resumen.worst_turn_s:.2f}s) · WER medio {resumen.mean_wer:.1%}",
        fg=typer.colors.GREEN,
    )
    if resumen.acumula_error:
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

    canal = Channel()
    if not canal.available:
        typer.secho("No hay Redis. Levantalo con `docker compose up -d redis`.", fg="red")
        raise typer.Exit(1)

    # El transcriptor se carga una vez y se reusa: son varios segundos de GPU
    # y no depende de la conversación
    from fluent_speak.simulator import default_ear

    typer.echo("Cargando el transcriptor...")
    oido = default_ear()
    oido.warm_up()

    colgadas = canal.rescatar_colgadas()
    if colgadas:
        typer.secho(
            f"Cerradas {len(colgadas)} conversaciones que quedaron a medias: "
            + ", ".join(colgadas),
            fg=typer.colors.YELLOW,
        )

    typer.secho("Esperando encargos de la interfaz...", fg=typer.colors.GREEN)
    while True:
        encargo = canal.take_job(timeout=10)
        if not encargo:
            continue
        typer.secho(f"\n==> {encargo.get('apertura', '')[:70]}", fg=typer.colors.CYAN)
        try:
            _correr_conversacion(
                encargo["apertura"],
                int(encargo.get("turnos", 10)),
                encargo.get("modelo", ""),
                encargo.get("voz_a", "es-AR-ElenaNeural"),
                encargo.get("voz_b", "es-AR-TomasNeural"),
                encargo.get("persona_a", PERSONA_A),
                encargo.get("persona_b", PERSONA_B),
                encargo.get("id", ""),
                oido,
                int(encargo.get("empujon", 6)),
                encargo.get("frase_final", ""),
            )
        except Exception as exc:  # noqa: BLE001 - un encargo roto no tumba el servicio
            typer.secho(f"    falló: {exc}", fg=typer.colors.RED)
            canal.finish({"error": str(exc)}, encargo.get("id", ""))
        else:
            # Si murió antes de publicar nada, no puede quedarse en "encargada"
            # para siempre: eso es lo que se ve como "esperando" sin fin
            ident = encargo.get("id", "")
            if canal.state(ident).get("estado") == "encargada":
                canal.finish({"error": "no llegó a arrancar"}, ident)


@app.command()
def simulate(
    apertura: str = typer.Argument(
        ...,
        help="Lo que escribís vos para arrancar, como si fueras uno más. Lo único que se les da.",
    ),
    turnos: int = typer.Option(20, help="Cuántos turnos en total, contando a los dos."),
    modelo: str = typer.Option("", help="Modelo para los dos. Por defecto, el de config."),
    voz_a: str = typer.Option("es-AR-ElenaNeural", help="Voz del primero."),
    voz_b: str = typer.Option("es-AR-TomasNeural", help="Voz del segundo."),
    persona_a: str = typer.Option(PERSONA_A, help="Quién es el primero. Carácter, no guion."),
    persona_b: str = typer.Option(PERSONA_B, help="Quién es el segundo. Carácter, no guion."),
) -> None:
    """Hace conversar a dos agentes por las cajas 2, 3 y 4.

    Vos escribís la primera frase, como si fueras un agente más. De ahí en
    adelante hablan solos: cada turno es la respuesta al anterior, sin guion.

    No hay micrófono: el audio que produce uno entra directo en el oído del otro.
    Los turnos se publican según ocurren, así que se pueden mirar en la interfaz
    mientras la conversación todavía está pasando.
    """
    typer.echo("Cargando las cajas...")
    _correr_conversacion(apertura, turnos, modelo, voz_a, voz_b, persona_a, persona_b)


@app.command()
def winner(
    max_wer: float = typer.Option(0.10, help="Techo de error para dar por válida una opción."),
) -> None:
    """Aplica la regla de decisión a los resultados ya guardados."""
    from fluent_speak.benchmark.runner import load, pick_winner

    if not RESULTADOS.is_file():
        typer.secho("No hay resultados todavía: ejecutá `fluent-speak bench`.", fg="red")
        raise typer.Exit(1)

    ganador, motivo = pick_winner(load(RESULTADOS), max_wer=max_wer)
    typer.secho(motivo, fg=typer.colors.GREEN if ganador else typer.colors.YELLOW)


@app.command()
def ui(port: int = typer.Option(8501, help="Puerto.")) -> None:
    """Abre la interfaz en el navegador."""
    vista = Path(__file__).parent / "ui" / "app.py"
    raise typer.Exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(vista), "--server.port", str(port)]
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
