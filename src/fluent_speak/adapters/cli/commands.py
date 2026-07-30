"""CLI de fluent-speak (entry point `fluent-speak`).

Comandos:
    fluent-speak ui         Lanza la interfaz Streamlit
    fluent-speak listen     Conversación por voz desde el micrófono local
    fluent-speak config     Muestra la configuración efectiva
    fluent-speak devices    Lista los micrófonos disponibles
    fluent-speak models     Lista los modelos del proveedor LLM configurado
"""

from __future__ import annotations

import asyncio
import signal
import subprocess
import sys
import threading
from pathlib import Path

import typer

from fluent_speak.kernel.settings import Settings, load_settings, resolve_settings_path
from fluent_speak.shared.logger_config import configure_logging

app = typer.Typer(
    help="Programa con la voz — asistente de programación conversacional.",
    no_args_is_help=True,
)

_APP_MODULE = Path(__file__).resolve().parents[1] / "streamlit_components" / "app.py"

# Audio más corto que esto (0,3 s a 16kHz/16-bit mono) no llega a ser una frase
_MIN_AUDIO_BYTES = int(0.3 * 16000 * 2)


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


_PATH_OPTION = typer.Option(None, "--path", help="Fichero TOML a leer (por defecto: autodetectar).")


@app.command()
def config(path: Path | None = _PATH_OPTION) -> None:
    """Muestra la configuración efectiva (TOML + defaults + entorno)."""
    typer.echo(f"# {path or resolve_settings_path()}")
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
def listen(
    mute: bool = typer.Option(False, "--mute", help="No reproducir la respuesta en voz."),
) -> None:
    """Conversación por voz desde el micrófono local (Ctrl+C para salir)."""
    settings = load_settings()
    typer.echo(
        f"LLM: {settings.llm.provider}/{settings.llm.model} · "
        f"STT: {settings.stt.model} · TTS: {settings.tts.provider}"
    )
    typer.echo("Hablá cuando quieras. Ctrl+C para salir.\n")

    try:
        asyncio.run(_listen_loop(settings, mute=mute))
    except RuntimeError as exc:
        typer.secho(str(exc), fg=typer.colors.RED)
        raise typer.Exit(1)


async def _listen_loop(settings: Settings, *, mute: bool) -> None:
    """Escucha el micrófono y ejecuta un turno de conversación por cada frase."""
    from fluent_speak.application.providers import Providers, build_vad
    from fluent_speak.application.voice_turn import DEFAULT_SYSTEM_PROMPT, run_voice_turn
    from fluent_speak.domain.service.conversation_service import ConversationService
    from fluent_speak.infrastructure.audio.playback import play_audio

    providers = Providers.from_settings(settings)
    vad = build_vad(settings)
    service = ConversationService()
    conversation = service.create_conversation(DEFAULT_SYSTEM_PROMPT)
    conversation.start()

    loop = asyncio.get_running_loop()
    # El VAD invoca los callbacks desde su hilo de captura: `busy` evita encadenar
    # turnos y, sobre todo, que el TTS se escuche a sí mismo por el micrófono.
    busy = threading.Event()

    async def handle_turn(audio: bytes) -> None:
        try:
            turn = await run_voice_turn(
                providers,
                conversation,
                audio,
                service=service,
                language=settings.stt.language,
                model=settings.llm.model,
                voice=settings.tts.voice,
            )
            if turn is None:
                return

            typer.secho(f"vos › {turn.transcript.text}", fg=typer.colors.CYAN)
            typer.secho(f"bot › {turn.response}\n", fg=typer.colors.GREEN)

            if not mute:
                await play_audio(turn.synthesis.audio_data, turn.synthesis.format)
        except Exception as exc:  # noqa: BLE001 - un turno fallido no corta la sesión
            typer.secho(f"Error en el turno: {exc}", fg=typer.colors.RED)
        finally:
            vad.clear_buffer()
            busy.clear()

    def on_speech_end() -> None:
        if busy.is_set():
            vad.clear_buffer()
            return

        audio = vad.captured_audio_bytes
        vad.clear_buffer()
        if len(audio) < _MIN_AUDIO_BYTES:
            return  # carraspeos y golpes de mesa

        busy.set()
        asyncio.run_coroutine_threadsafe(handle_turn(audio), loop)

    # Ctrl+C tiene que llegar al hilo de captura, que no lo recibe por sí solo
    loop.add_signal_handler(signal.SIGINT, vad.stop)

    await vad.listen(
        on_speech_start=lambda: None,
        on_speech_end=on_speech_end,
        silence_threshold_seconds=settings.vad.silence_threshold_ms / 1000,
    )
    typer.echo("\nHasta luego.")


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
