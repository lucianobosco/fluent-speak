"""CLI de fluent-speak.

fluent-speak bench      mide todas las combinaciones de transcripción
fluent-speak winner     aplica la regla de decisión a lo ya medido
fluent-speak ui         abre el benchmark en el navegador
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer

app = typer.Typer(help="Transcriptor y su banco de pruebas.", no_args_is_help=True)

RESULTADOS = Path("data/benchmark.json")
RESULTADOS_VOZ = Path("data/benchmark-voz.json")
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


# Motores de voz a comparar. Daniela viene del sistema anterior: la misma voz
# en dos formatos, entrenada para Piper y como referencia de clonado para XTTS.
VOCES_A_MEDIR = [
    ("piper", "data/voces/es_AR-daniela-high.onnx"),
    # Masculinas de acento cercano, para poder elegir por oído
    ("edge", "es-AR-TomasNeural"),
    ("edge", "es-UY-MateoNeural"),
    ("edge", "es-CL-LorenzoNeural"),
    ("edge", "es-MX-JorgeNeural"),
    ("edge", "es-CO-GonzaloNeural"),
    ("edge", "es-ES-AlvaroNeural"),
    ("edge", "es-AR-ElenaNeural"),
    # La tuya de siempre, clonada
    ("xtts", "data/voces/ref_daniela.wav"),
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

    a_medir = [(m, v) for m, v in VOCES_A_MEDIR if not only or only in m]
    resultados = []

    for numero, (motor, voz) in enumerate(a_medir, start=1):
        typer.secho(f"[{numero}/{len(a_medir)}] {motor} · {Path(voz).stem}", fg=typer.colors.CYAN)
        resultado = run_voice(VoiceConfig(engine=motor, voice=voz), oido)
        resultados.append(resultado)

        if resultado.error:
            typer.secho(f"    falló: {resultado.error}", fg=typer.colors.RED)
        else:
            typer.echo(
                f"    WER de vuelta {resultado.wer:.1%} · primer audio "
                f"{resultado.first_chunk_s:.2f}s · {resultado.speed_ratio:.1f}x tiempo real"
                f" · {resultado.vram_mb} MB"
            )
        save(resultados, RESULTADOS_VOZ)

    ganador, motivo = pick_winner(resultados, max_wer=max_wer)
    typer.echo()
    typer.secho(motivo, fg=typer.colors.GREEN if ganador else typer.colors.YELLOW)
    typer.echo("\nEscuchá las muestras en la interfaz para juzgar la naturalidad.")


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
    """Abre el benchmark en el navegador."""
    vista = Path(__file__).parent / "benchmark" / "app.py"
    raise typer.Exit(
        subprocess.call(
            [sys.executable, "-m", "streamlit", "run", str(vista), "--server.port", str(port)]
        )
    )


def main() -> None:
    app()


if __name__ == "__main__":
    main()
