"""Reproducción de audio en el host o dentro del contenedor.

No hay un port de dominio para esto: reproducir es un detalle de la interfaz CLI,
igual que `st.audio` lo es de la interfaz web. Se apoya en los reproductores de
línea de comandos que haya disponibles en vez de añadir otra dependencia binaria.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

# Reproductores por orden de preferencia. ffplay y mpv aceptan cualquier formato;
# el resto son específicos, así que se anota qué formatos sabe tocar cada uno.
_PLAYERS: tuple[tuple[str, list[str], frozenset[str] | None], ...] = (
    ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "error"], None),
    ("mpv", ["--no-video", "--really-quiet"], None),
    ("paplay", [], frozenset({"wav"})),
    ("aplay", ["-q"], frozenset({"wav"})),
    ("mpg123", ["-q"], frozenset({"mp3"})),
)


def select_player(
    audio_format: str,
    which: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    """Elige el primer reproductor disponible que sepa tocar `audio_format`.

    Args:
        audio_format: Extensión del audio ("wav", "mp3", ...).
        which: Localizador de binarios; inyectable para poder testearlo.

    Returns:
        El comando (sin el fichero) o None si no hay ningún reproductor válido.
    """
    fmt = audio_format.lower().lstrip(".")
    for binary, args, supported in _PLAYERS:
        if supported is not None and fmt not in supported:
            continue
        path = which(binary)
        if path:
            return [path, *args]
    return None


async def play_audio(audio_data: bytes, audio_format: str = "wav") -> bool:
    """Reproduce el audio y espera a que termine.

    Returns:
        True si se reprodujo, False si no había reproductor o falló.
    """
    if not audio_data:
        return False

    command = select_player(audio_format)
    if command is None:
        logger.warning(
            f"No hay reproductor para '{audio_format}'. "
            "Instalá ffmpeg (ffplay) para escuchar las respuestas."
        )
        return False

    with tempfile.NamedTemporaryFile(suffix=f".{audio_format}", delete=False) as tmp:
        tmp.write(audio_data)
        tmp_path = Path(tmp.name)

    try:
        process = await asyncio.create_subprocess_exec(
            *command,
            str(tmp_path),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        returncode = await process.wait()
        if returncode != 0:
            logger.warning(f"{command[0]} terminó con código {returncode}")
            return False
        return True
    finally:
        tmp_path.unlink(missing_ok=True)
