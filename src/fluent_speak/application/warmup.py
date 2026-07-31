"""Precalentado de los modelos, para que la primera frase no pague la carga.

Sin esto, el primer turno de cada sesión tarda varios segundos de más: Whisper
carga pesos del disco a la GPU y Ollama sube el modelo a VRAM. Se nota justo en
el peor momento, cuando acabás de hablar por primera vez y no pasa nada.

Va en `application/` porque lo necesitan por igual la terminal y cualquier UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from collections.abc import Callable
from pathlib import Path

from fluent_speak.domain.model.conversation import Message
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

# Un segundo de silencio a 16 kHz: suficiente para que el STT cargue el modelo
_SILENCIO = b"\x00\x00" * 16000

# Dónde deja cada motor sus pesos, para poder mirar cuánto lleva descargado.
# La primera vez son gigas y sin verlo parece que la app se colgó.
# Techo por paso. Cargar XTTS en GPU ronda el minuto la primera vez de cada
# proceso; más allá de esto algo va mal y es mejor seguir sin ese motor que
# dejar la sesión colgada para siempre.
_LIMITE_POR_PASO = 300.0

_CACHES = {
    "transcripción": os.getenv("HF_HOME", ""),
    "voz": os.getenv("TTS_HOME", ""),
}


async def warm_up(
    providers,
    *,
    language: str | None = None,
    model: str | None = None,
    voice: str | None = None,
    speaker_verifier=None,
    on_step: Callable[[str], None] | None = None,
    on_progress: Callable[[str, str], None] | None = None,
) -> dict[str, float]:
    """Carga los modelos haciendo una pasada mínima por cada uno.

    Cada paso va por separado y no interrumpe a los demás: que falle el TTS no
    debe impedir que el STT quede caliente.

    Args:
        providers: Bundle con `.stt`, `.llm` y `.tts`.
        speaker_verifier: Si se pasa, también se carga su modelo ONNX.
        on_step: Se llama con el nombre de cada paso al empezarlo.
        on_progress: Se llama con (paso, texto) mientras crece la descarga.

    Returns:
        Segundos que costó cada paso, para poder enseñarlos o loguearlos.
    """
    tiempos: dict[str, float] = {}

    async def paso(nombre: str, corutina) -> None:
        if on_step is not None:
            on_step(nombre)
        inicio = time.monotonic()
        tarea = asyncio.ensure_future(corutina)
        vigilante = asyncio.ensure_future(_vigilar(nombre, tarea, on_progress))
        try:
            await asyncio.wait_for(tarea, timeout=_LIMITE_POR_PASO)
        except TimeoutError:
            logger.warning(f"Precalentado de {nombre} tardó más de {_LIMITE_POR_PASO:.0f}s")
            return
        except Exception as exc:  # noqa: BLE001 - un paso fallido no bloquea el resto
            logger.warning(f"Precalentado de {nombre} falló: {exc}")
            return
        finally:
            vigilante.cancel()
        tiempos[nombre] = time.monotonic() - inicio

    await paso("transcripción", providers.stt.transcribe(_SILENCIO, language=language))

    await paso(
        "modelo",
        providers.llm.generate(
            [Message.user("hola")],
            model=model,
            max_tokens=1,
        ),
    )

    await paso("voz", providers.tts.synthesize("Listo.", voice=voice))

    if speaker_verifier is not None:
        # `active` dispara la carga del ONNX, que si no costaría el primer turno
        await paso("reconocimiento de voz", asyncio.to_thread(lambda: speaker_verifier.active))

    total = sum(tiempos.values())
    detalle = ", ".join(f"{k} {v:.1f}s" for k, v in tiempos.items())
    logger.info(f"Modelos listos en {total:.1f}s ({detalle})")
    return tiempos


async def _vigilar(nombre: str, tarea, on_progress) -> None:
    """Informa de cuánto ha crecido la caché mientras el paso está en marcha.

    Es indirecto a propósito: Coqui y HuggingFace descargan con barras de tqdm
    que no se pueden leer desde aquí sin acoplarse a sus internos. Mirar el
    tamaño del directorio da la misma información y no se rompe nunca.
    """
    if on_progress is None:
        return
    carpeta = _CACHES.get(nombre) or ""
    if not carpeta or not Path(carpeta).is_dir():
        return

    inicial = _tamano(carpeta)
    while not tarea.done():
        await asyncio.sleep(0.7)
        crecido = _tamano(carpeta) - inicial
        if crecido > 5_000_000:  # por debajo de 5 MB no es una descarga
            on_progress(nombre, f"{crecido / 1_000_000_000:.2f} GB descargados")


def _tamano(carpeta: str) -> int:
    """Bytes que ocupa un directorio. Ignora lo que no se pueda leer."""
    total = 0
    for raiz, _, ficheros in os.walk(carpeta):
        for f in ficheros:
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(raiz, f))
    return total
