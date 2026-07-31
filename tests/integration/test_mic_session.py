"""Tests de la sesión de micrófono en segundo plano.

Lo que se prueba aquí es el ciclo de vida y el trasvase de estado entre el hilo
de escucha y quien lo consulta, sin tocar hardware.
"""

from __future__ import annotations

import threading
import time

import pytest

from fluent_speak.application.mic_session import MicSession, get_session
from fluent_speak.domain.service.conversation_service import ConversationService
from fluent_speak.kernel.settings import Settings
from tests.fakes import FakeLLM, FakeProviders, FakeSTT, FakeTTS
from tests.integration.test_listen_session import AUDIO, FakeVAD


@pytest.fixture
def service() -> ConversationService:
    return ConversationService()


def _esperar(condicion, timeout: float = 5.0) -> bool:
    """Espera activa corta: el hilo de escucha va a su ritmo."""
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        if condicion():
            return True
        time.sleep(0.02)
    return False


def test_the_session_runs_a_turn_and_finishes(service):
    conversation = service.create_conversation("sys")
    providers = FakeProviders.build()
    session = MicSession()

    session.start(
        Settings(),
        conversation,
        service,
        play_response=False,
        providers=providers,
        vad=FakeVAD([AUDIO]),
    )

    assert _esperar(lambda: not session.running), "la sesión no terminó"
    assert [m.role for m in conversation.messages] == ["system", "user", "assistant"]
    assert session.snapshot().error is None


def test_the_synthesised_audio_is_filed_under_its_message(service):
    conversation = service.create_conversation("sys")
    session = MicSession()

    session.start(
        Settings(),
        conversation,
        service,
        play_response=False,
        providers=FakeProviders.build(),
        vad=FakeVAD([AUDIO]),
    )
    assert _esperar(lambda: not session.running)

    audios = session.snapshot().audio_by_message
    clave = conversation.messages[-1].timestamp.isoformat()
    assert audios[clave] == ("mp3", b"audio-mp3")


def test_starting_twice_does_not_launch_a_second_thread(service):
    conversation = service.create_conversation("sys")
    session = MicSession()
    turn_done = threading.Event()

    # Un VAD que no termina hasta que se lo digan, para que la sesión siga viva
    vad = FakeVAD([AUDIO, AUDIO, AUDIO], turn_done)
    session.start(
        Settings(),
        conversation,
        service,
        play_response=False,
        providers=FakeProviders.build(),
        vad=vad,
    )
    primer_hilo = session._thread

    session.start(Settings(), conversation, service, providers=FakeProviders.build(), vad=vad)
    assert session._thread is primer_hilo

    turn_done.set()
    session.stop()
    assert not session.running


def test_stop_is_safe_when_nothing_is_running():
    session = MicSession()
    session.stop()  # no debe lanzar
    assert not session.running


def test_a_broken_provider_surfaces_as_an_error_and_stops(service):
    class VADRoto(FakeVAD):
        async def listen(self, *args, **kwargs):
            raise RuntimeError("no hay micrófono")

    session = MicSession()
    session.start(
        Settings(),
        service.create_conversation("sys"),
        service,
        play_response=False,
        providers=FakeProviders.build(),
        vad=VADRoto([]),
    )

    assert _esperar(lambda: not session.running)
    assert "no hay micrófono" in (session.snapshot().error or "")


def test_the_snapshot_is_a_copy(service):
    session = MicSession()
    foto = session.snapshot()
    foto.audio_by_message["x"] = ("mp3", b"")

    assert session.snapshot().audio_by_message == {}


def test_the_process_shares_a_single_session():
    assert get_session() is get_session()


async def test_a_turn_in_flight_survives_the_session_ending(service):
    """Si el VAD termina con un turno a medias, no se puede perder.

    Era un fallo real: `asyncio.run` cerraba el bucle al retornar `listen` y se
    llevaba por delante los turnos en curso, sin error ni rastro.
    """
    import asyncio as aio

    class LentoLLM(FakeLLM):
        async def generate(self, messages, model=None, **kwargs):
            await aio.sleep(0.3)  # el VAD ya habrá terminado
            return self.response

    providers = FakeProviders(stt=FakeSTT(), llm=LentoLLM(), tts=FakeTTS())
    conversation = service.create_conversation("sys")
    session = MicSession()

    session.start(
        Settings(),
        conversation,
        service,
        play_response=False,
        providers=providers,
        vad=FakeVAD([AUDIO]),
    )

    assert _esperar(lambda: not session.running, timeout=10)
    assert [m.role for m in conversation.messages] == ["system", "user", "assistant"]
