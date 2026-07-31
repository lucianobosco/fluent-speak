"""Test de la sesión de escucha continua.

Lo frágil aquí no es el turno (eso lo cubre test_voice_turn) sino el cableado:
el VAD llama a los callbacks desde su hilo de captura y hay que trasvasarlos al
event loop sin encadenar turnos ni procesar el eco del propio asistente.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from fluent_speak.application.listen_session import run_listen_session
from fluent_speak.domain.service.conversation_service import ConversationService
from tests.fakes import FakeLLM, FakeProviders, FakeSTT, FakeTTS

AUDIO = b"\x01\x02" * 5000  # ~0,6 s, por encima del mínimo
CORTO = b"\x01\x02" * 10  # ~1 ms: una tos


class FakeVAD:
    """VAD de mentira: emite las frases que se le indiquen desde otro hilo.

    Reproduce la parte que importa del adapter real: `listen` bloquea en un hilo
    aparte y los callbacks se invocan desde ahí, no desde el event loop.

    Si se le pasa `turn_done`, espera a que cada turno termine antes de emitir la
    frase siguiente, que es lo que hace una persona: hablar, escuchar, responder.
    Sin esa espera se simula a alguien hablando encima del asistente.
    """

    def __init__(self, phrases: list[bytes], turn_done: threading.Event | None = None):
        self._phrases = phrases
        self._turn_done = turn_done
        self._buffer = b""
        self._lock = threading.Lock()
        self.stopped = False

    @property
    def captured_audio_bytes(self) -> bytes:
        with self._lock:
            return self._buffer

    def clear_buffer(self) -> None:
        with self._lock:
            self._buffer = b""

    def stop(self) -> None:
        self.stopped = True

    async def listen(self, on_speech_start, on_speech_end, silence_threshold_seconds=1.5):
        def capture() -> None:
            for phrase in self._phrases:
                on_speech_start()
                with self._lock:
                    self._buffer = phrase
                on_speech_end()
                if self._turn_done is not None:
                    assert self._turn_done.wait(timeout=5), "el turno no terminó"
                    self._turn_done.clear()
            self.stop()

        await asyncio.to_thread(capture)


async def _drain() -> None:
    """Cede el control para que terminen los turnos lanzados desde el hilo del VAD."""
    for _ in range(50):
        await asyncio.sleep(0)


@pytest.fixture
def providers() -> FakeProviders:
    return FakeProviders.build()


@pytest.fixture
def service() -> ConversationService:
    return ConversationService()


@pytest.fixture
def turn_done() -> threading.Event:
    return threading.Event()


async def test_each_phrase_produces_a_turn(providers, service, turn_done):
    conversation = service.create_conversation("sys")
    turns = []

    async def collect(turn):
        turns.append(turn)
        turn_done.set()

    await run_listen_session(
        providers,
        FakeVAD([AUDIO, AUDIO], turn_done),
        conversation,
        service=service,
        on_turn=collect,
    )
    await _drain()

    assert len(turns) == 2
    # system + (user, assistant) por cada frase
    assert conversation.message_count == 5


async def test_speech_while_processing_is_dropped(service):
    """Hablar encima del asistente descarta esa frase: es lo que evita el eco.

    El primer turno se bloquea a propósito hasta que la segunda frase ya se ha
    emitido. Sin ese cerrojo la prueba dependía de quién ganase la carrera y
    fallaba de vez en cuando bajo carga.
    """
    segunda_emitida = threading.Event()

    class LLMQueEspera(FakeLLM):
        async def generate(self, messages, model=None, **kwargs):
            # Suelta solo cuando el VAD ya intentó colar la segunda frase
            await asyncio.get_running_loop().run_in_executor(None, segunda_emitida.wait, 5)
            return self.response

    class VADQueAvisa(FakeVAD):
        def __init__(self, frases):
            super().__init__(frases)
            self._emitidas = 0

        async def listen(self, on_speech_start, on_speech_end, silence_threshold_seconds=1.5):
            def capture():
                for frase in self._phrases:
                    on_speech_start()
                    with self._lock:
                        self._buffer = frase
                    on_speech_end()
                    self._emitidas += 1
                    if self._emitidas == 2:
                        segunda_emitida.set()
                self.stop()

            await asyncio.to_thread(capture)

    providers = FakeProviders(stt=FakeSTT(), llm=LLMQueEspera(), tts=FakeTTS())
    conversation = service.create_conversation("sys")

    await run_listen_session(providers, VADQueAvisa([AUDIO, AUDIO]), conversation, service=service)
    await _drain()

    assert len(providers.stt.calls) == 1
    assert conversation.message_count == 3  # system + un solo turno


async def test_short_audio_is_discarded(providers, service):
    conversation = service.create_conversation("sys")

    await run_listen_session(providers, FakeVAD([CORTO]), conversation, service=service)
    await _drain()

    assert conversation.message_count == 1  # solo el system prompt
    assert providers.stt.calls == []


async def test_the_buffer_is_cleared_after_every_turn(providers, service):
    conversation = service.create_conversation("sys")
    vad = FakeVAD([AUDIO])

    await run_listen_session(providers, vad, conversation, service=service)
    await _drain()

    assert vad.captured_audio_bytes == b""


async def test_a_failing_turn_does_not_kill_the_session(service, turn_done):
    class BrokenOnce(FakeLLM):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def generate(self, messages, model=None, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("timeout del LLM")
            return self.response

    providers = FakeProviders(stt=FakeSTT(), llm=BrokenOnce(), tts=FakeTTS())
    conversation = service.create_conversation("sys")
    errors: list[Exception] = []

    async def on_turn(_turn):
        turn_done.set()

    def on_error(exc):
        errors.append(exc)
        turn_done.set()

    await run_listen_session(
        providers,
        FakeVAD([AUDIO, AUDIO], turn_done),
        conversation,
        service=service,
        on_turn=on_turn,
        on_error=on_error,
    )
    await _drain()

    assert len(errors) == 1
    assert "timeout del LLM" in str(errors[0])
    # La segunda frase se procesó igual
    assert conversation.messages[-1].role == "assistant"


async def test_language_and_model_reach_the_providers(providers, service):
    conversation = service.create_conversation("sys")

    await run_listen_session(
        providers,
        FakeVAD([AUDIO]),
        conversation,
        service=service,
        language="es",
        model="llama3.1",
        voice="es-ES-AlvaroNeural",
    )
    await _drain()

    assert providers.stt.calls[0][1] == "es"
    assert providers.llm.seen_model == "llama3.1"
    assert providers.tts.seen_voice == "es-ES-AlvaroNeural"
