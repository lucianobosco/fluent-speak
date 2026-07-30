"""CLI de fluent-speak (entry point `fluent-speak`).

Comandos:
    fluent-speak ui         Lanza la interfaz Streamlit
    fluent-speak config     Muestra la configuración efectiva
    fluent-speak devices    Lista los micrófonos disponibles
    fluent-speak models     Lista los modelos del proveedor LLM configurado
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path

import typer

from fluent_speak.kernel.settings import DEFAULT_SETTINGS_PATH, load_settings
from fluent_speak.shared.logger_config import configure_logging

app = typer.Typer(
    help="Programa con la voz — asistente de programación conversacional.",
    no_args_is_help=True,
)

_APP_MODULE = Path(__file__).resolve().parents[1] / "streamlit_components" / "app.py"


@app.callback()
def _main(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Log a nivel DEBUG."),
) -> None:
    configure_logging("DEBUG" if verbose else "INFO")


@app.command()
def ui(
    port: int = typer.Option(8501, help="Puerto donde servir la interfaz."),
) -> None:
    """Lanza la interfaz Streamlit."""
    typer.echo(f"Abriendo la UI en http://localhost:{port}")
    raise typer.Exit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(_APP_MODULE),
                "--server.port",
                str(port),
            ]
        )
    )


_PATH_OPTION = typer.Option(DEFAULT_SETTINGS_PATH, "--path", help="Fichero TOML a leer.")


@app.command()
def config(path: Path = _PATH_OPTION) -> None:
    """Muestra la configuración efectiva (TOML + defaults + entorno)."""
    settings = load_settings(path)
    for section, values in settings.to_dict().items():
        typer.echo(f"[{section}]")
        for key, value in values.items():
            # No imprimir credenciales en claro
            shown = "***" if key == "api_key" and value else value
            typer.echo(f"  {key} = {shown!r}")


@app.command()
def devices() -> None:
    """Lista los micrófonos disponibles."""
    from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD

    try:
        microphones = WebRTCVAD.list_available_microphones()
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1)

    if not microphones:
        typer.echo("No se encontraron dispositivos de entrada.")
        return

    for mic in microphones:
        typer.echo(f"  [{mic['index']}] {mic['name']} ({mic['sample_rate']} Hz)")


@app.command()
def models() -> None:
    """Lista los modelos disponibles en el proveedor LLM configurado."""
    from fluent_speak.application.providers import build_llm

    settings = load_settings()
    llm = build_llm(settings)

    available = asyncio.run(llm.list_available_models())
    if not available:
        typer.secho(
            f"No se pudieron listar modelos de '{settings.llm.provider}'. "
            "¿Está el servidor levantado / la API key configurada?",
            fg=typer.colors.YELLOW,
        )
        raise typer.Exit(1)

    for name in available:
        typer.echo(f"  {name}")


def main() -> None:
    """Entry point declarado en pyproject.toml."""
    app()


if __name__ == "__main__":
    main()
