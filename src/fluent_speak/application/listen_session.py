"""Sesión de escucha continua: el VAD abre y cierra cada turno.

Vive en `application/` y no en la CLI para poder probar el cableado con dobles:
el trasvase del hilo de captura al event loop y el control de reentrada son la
parte frágil, y no se ejercitan solos.

La presentación (imprimir, reproducir) se inyecta con `on_turn`.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Awaitable, Callable

from fluent_speak.application.voice_turn import VoiceTurn, run_voice_turn
from fluent_speak.domain.model.conversation import Conversation
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)

# Audio más corto que esto (0,3 s a 16kHz/16-bit mono) no llega a ser una frase
DEFAULT_MIN_AUDIO_BYTES = int(0.3 * 16000 * 2)


async def run_listen_session(
    providers,
    vad,
    conversation: Conversation,
    *,
    service: ConversationService | None = None,
    on_turn: Callable[[VoiceTurn], Awaitable[None]] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    speaker_verifier=None,
    on_speaker_match: Callable[[float | None], None] | None = None,
    language: str | None = None,
    model: str | None = None,
    voice: str | None = None,
    silence_threshold_seconds: float = 1.5,
    min_audio_bytes: int = DEFAULT_MIN_AUDIO_BYTES,
) -> None:
    """Escucha el micrófono y ejecuta un turno por cada frase, hasta `vad.stop()`.

    Args:
        providers: Bundle con `.stt`, `.llm` y `.tts`.
        vad: Detector de actividad de voz ya construido.
        conversation: Conversación donde se acumulan los mensajes.
        service: Servicio de dominio (por defecto uno nuevo).
        on_turn: Corrutina a la que se le pasa cada turno completado.
        on_error: Callback síncrono para los turnos que fallan; si es None, se loguea.
        speaker_verifier: Descarta el audio que no sea del dueño. None = no filtrar.
        on_speaker_match: Recibe el parecido de cada intento, para poder calibrar.
        silence_threshold_seconds: Silencio que cierra el turno.
        min_audio_bytes: Por debajo de esto se descarta el audio (toses, golpes).
    """
    service = service or ConversationService()
    loop = asyncio.get_running_loop()

    # El VAD llama a los callbacks desde su hilo de captura. `busy` evita encadenar
    # turnos y, sobre todo, que el TTS se escuche a sí mismo por el micrófono.
    busy = threading.Event()

    # Los turnos se lanzan desde el hilo del VAD y viven en este bucle. Hay que
    # quedarse con ellos: si `listen` retorna mientras uno está a medias, cerrar
    # el bucle lo mataría sin dejar rastro.
    en_curso: list = []

    async def handle_turn(audio: bytes) -> None:
        try:
            if speaker_verifier is not None:
                match = await speaker_verifier.verify(audio)
                if on_speaker_match is not None:
                    on_speaker_match(match.similarity)
                if not match.accepted:
                    logger.info(f"Descartado: no parece tu voz (parecido {match.similarity:.2f})")
                    return

            turn = await run_voice_turn(
                providers,
                conversation,
                audio,
                service=service,
                language=language,
                model=model,
                voice=voice,
            )
            if turn is not None and on_turn is not None:
                await on_turn(turn)
        except Exception as exc:  # un turno fallido no corta la sesión
            if on_error is not None:
                on_error(exc)
            else:
                logger.exception(f"Turno fallido: {exc}")
        finally:
            # Lo que haya entrado mientras hablaba el asistente no es del usuario
            vad.clear_buffer()
            busy.clear()

    def on_speech_end() -> None:
        if busy.is_set():
            vad.clear_buffer()
            return

        audio = vad.captured_audio_bytes
        vad.clear_buffer()
        if len(audio) < min_audio_bytes:
            logger.debug(f"Audio descartado: {len(audio)} bytes")
            return

        busy.set()
        en_curso.append(asyncio.run_coroutine_threadsafe(handle_turn(audio), loop))

    try:
        await vad.listen(
            on_speech_start=lambda: None,
            on_speech_end=on_speech_end,
            silence_threshold_seconds=silence_threshold_seconds,
        )
    finally:
        await _esperar_turnos(en_curso)


async def _esperar_turnos(en_curso: list, timeout: float = 30.0) -> None:
    """Espera a los turnos que quedaron a medias antes de soltar el bucle."""
    pendientes = [f for f in en_curso if not f.done()]
    if not pendientes:
        return

    logger.debug(f"Esperando {len(pendientes)} turno(s) en curso")
    for futuro in pendientes:
        try:
            await asyncio.wait_for(asyncio.wrap_future(futuro), timeout=timeout)
        except TimeoutError:
            logger.warning("Un turno no terminó a tiempo y se descarta")
        except Exception as exc:  # noqa: BLE001 - ya se reportó en handle_turn
            logger.debug(f"Turno terminado con error: {exc}")
