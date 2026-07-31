"""Escucha continua en segundo plano, para interfaces que no pueden bloquearse.

`run_listen_session()` bloquea hasta que se para, que es justo lo que quiere la
terminal: `fluent-speak listen` se queda en primer plano y ya está. Pero una UI
que redibuja (Streamlit) o un servicio que atiende peticiones no puede quedarse
ahí colgado, así que esto envuelve el mismo bucle en un hilo y expone su estado
para consultarlo.

No depende de ninguna interfaz concreta: la terminal sigue usando
`run_listen_session` directamente y cualquier otra puede usar esto.

El micrófono es un recurso único de la máquina, así que el gestor es un
singleton de módulo: solo una sesión escucha a la vez. Y captura el micrófono
**de donde corre el proceso**, que con una UI web no tiene por qué ser el mismo
equipo desde el que la mirás.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass, field

from fluent_speak.application.listen_session import run_listen_session
from fluent_speak.application.providers import Providers, build_speaker_verifier, build_vad
from fluent_speak.application.voice_turn import VoiceTurn
from fluent_speak.application.warmup import warm_up
from fluent_speak.domain.model.conversation import Conversation
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.kernel.settings import Settings
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)


@dataclass
class SessionState:
    """Foto del estado de la sesión, para pintarla sin tocar el hilo."""

    running: bool = False
    error: str | None = None
    # Paso de precalentado en curso ("transcripción", "modelo"...), o None si ya está listo
    warming: str | None = None
    # Nivel de entrada 0-100 de lo último que oyó el micrófono
    input_level: int = 0
    # Audio sintetizado por mensaje del asistente, con la misma clave que usa la UI
    audio_by_message: dict[str, tuple[str, bytes]] = field(default_factory=dict)


class MicSession:
    """Arranca y para el bucle de escucha en un hilo propio."""

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._vad = None
        self._lock = threading.Lock()
        self._state = SessionState()

    # -- consulta -----------------------------------------------------------

    @property
    def running(self) -> bool:
        with self._lock:
            return self._state.running

    def snapshot(self) -> SessionState:
        """Copia del estado, segura de leer desde el hilo de Streamlit."""
        with self._lock:
            vad = self._vad
            return SessionState(
                running=self._state.running,
                error=self._state.error,
                warming=self._state.warming,
                input_level=getattr(vad, "input_level", 0) if vad else 0,
                audio_by_message=dict(self._state.audio_by_message),
            )

    # -- control ------------------------------------------------------------

    def start(
        self,
        settings: Settings,
        conversation: Conversation,
        service: ConversationService,
        *,
        play_response: bool = True,
        providers=None,
        vad=None,
    ) -> None:
        """Empieza a escuchar. No hace nada si ya está en marcha.

        `providers` y `vad` existen para poder probar esto sin micrófono: si no
        se pasan, se construyen desde la configuración.
        """
        with self._lock:
            if self._state.running:
                return
            self._state = SessionState(running=True, warming="preparando")

        # Dos lectores del mismo hw: pueden estorbarse en ALSA directo
        from fluent_speak.application.level_monitor import get_level_monitor

        get_level_monitor().stop()

        self._thread = threading.Thread(
            target=self._run,
            args=(settings, conversation, service, play_response, providers, vad),
            name="fluent-speak-mic",
            daemon=True,
        )
        self._thread.start()
        logger.info("Sesión de micrófono iniciada")

    def stop(self, timeout: float = 5.0) -> None:
        """Pide al bucle que termine y espera a que el hilo muera."""
        vad = self._vad
        if vad is not None:
            vad.stop()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        with self._lock:
            self._state.running = False
        logger.info("Sesión de micrófono detenida")

    # -- interno ------------------------------------------------------------

    def _run(
        self,
        settings: Settings,
        conversation: Conversation,
        service: ConversationService,
        play_response: bool,
        providers,
        vad,
    ) -> None:
        try:
            asyncio.run(
                self._listen(settings, conversation, service, play_response, providers, vad)
            )
        except Exception as exc:  # hay que enseñarlo en la UI, no morir
            logger.exception("La sesión de micrófono terminó con error")
            with self._lock:
                self._state.error = str(exc)
        finally:
            with self._lock:
                self._state.running = False
            self._vad = None

    async def _listen(
        self,
        settings: Settings,
        conversation: Conversation,
        service: ConversationService,
        play_response: bool,
        providers=None,
        vad=None,
    ) -> None:
        from fluent_speak.infrastructure.audio.playback import play_audio

        providers = providers or Providers.from_settings(settings)
        self._vad = vad or build_vad(settings)
        verificador = build_speaker_verifier(settings)

        # Cargar los modelos antes de escuchar: si no, la primera frase de la
        # conversación paga varios segundos de carga justo al hablar.
        def anotar_paso(nombre: str) -> None:
            with self._lock:
                self._state.warming = nombre

        def anotar_progreso(nombre: str, detalle: str) -> None:
            with self._lock:
                self._state.warming = f"{nombre} · {detalle}"

        await warm_up(
            providers,
            language=settings.stt.language,
            model=settings.llm.model,
            voice=settings.tts.voice,
            speaker_verifier=verificador,
            on_step=anotar_paso,
            on_progress=anotar_progreso,
        )
        with self._lock:
            self._state.warming = None

        async def on_turn(turn: VoiceTurn) -> None:
            # La respuesta suena en los altavoces del servidor mientras el VAD
            # sigue en pausa por el turno en curso: así no se escucha a sí mismo.
            if play_response and turn.synthesis.audio_data:
                await play_audio(turn.synthesis.audio_data, turn.synthesis.format)

            if turn.synthesis.audio_data and conversation.messages:
                key = conversation.messages[-1].timestamp.isoformat()
                with self._lock:
                    self._state.audio_by_message[key] = (
                        turn.synthesis.format,
                        turn.synthesis.audio_data,
                    )

        def on_error(exc: Exception) -> None:
            with self._lock:
                self._state.error = str(exc)

        await run_listen_session(
            providers,
            self._vad,
            conversation,
            service=service,
            on_turn=on_turn,
            on_error=on_error,
            speaker_verifier=verificador,
            language=settings.stt.language,
            model=settings.llm.model,
            voice=settings.tts.voice,
            silence_threshold_seconds=settings.vad.silence_threshold_ms / 1000,
        )


# El micrófono es único: una sola sesión por proceso
_session = MicSession()


def get_session() -> MicSession:
    """Devuelve la sesión de micrófono del proceso."""
    return _session
