"""Test de integración del turno de voz completo con dobles de los ports.

Verifica que STT → LLM → TTS se encadenan bien y que la conversación queda
consistente, sin tocar red, micrófono ni modelos.
"""

from __future__ import annotations

import pytest

from fluent_speak.application.voice_turn import run_voice_turn
from fluent_speak.domain.model.conversation import ConversationStatus
from fluent_speak.domain.service.conversation_service import ConversationService
from tests.fakes import FakeLLM, FakeProviders, FakeSTT, FakeTTS


@pytest.fixture
def providers() -> FakeProviders:
    return FakeProviders.build()


@pytest.fixture
def service() -> ConversationService:
    return ConversationService()


async def test_turn_chains_stt_llm_and_tts(providers, service):
    conv = service.create_conversation("sos un asistente")

    turn = await run_voice_turn(
        providers,
        conv,
        b"audio-crudo",
        service=service,
        language="es",
        model="llama3.1",
        voice="es-ES-AlvaroNeural",
    )

    assert turn is not None
    assert turn.transcript.text == providers.stt.text
    assert turn.response == providers.llm.response
    assert turn.synthesis.audio_data == b"audio-mp3"

    # Cada adapter recibió lo que le tocaba
    assert providers.stt.calls == [(b"audio-crudo", "es")]
    assert providers.llm.seen_model == "llama3.1"
    assert providers.tts.seen_text == providers.llm.response
    assert providers.tts.seen_voice == "es-ES-AlvaroNeural"


async def test_turn_records_both_messages_in_the_conversation(providers, service):
    conv = service.create_conversation("sos un asistente")

    await run_voice_turn(providers, conv, b"audio", service=service)

    assert [m.role for m in conv.messages] == ["system", "user", "assistant"]
    assert conv.messages[1].content == providers.stt.text
    assert conv.messages[2].content == providers.llm.response


async def test_llm_receives_the_system_prompt_and_the_new_user_message(providers, service):
    conv = service.create_conversation("sos un asistente")

    await run_voice_turn(providers, conv, b"audio", service=service)

    roles = [m.role for m in providers.llm.seen_messages]
    assert roles == ["system", "user"]


async def test_empty_transcription_skips_llm_and_tts(service):
    providers = FakeProviders(stt=FakeSTT(text="   "), llm=FakeLLM(), tts=FakeTTS())
    conv = service.create_conversation("sos un asistente")

    turn = await run_voice_turn(providers, conv, b"audio", service=service)

    assert turn is None
    assert conv.message_count == 1  # solo el system prompt
    assert providers.tts.seen_text is None


async def test_history_is_truncated_before_calling_the_llm(providers, service):
    conv = service.create_conversation("sos un asistente")
    for i in range(20):
        service.add_user_message(conv, f"m{i}")

    await run_voice_turn(providers, conv, b"audio", service=service, max_history=5)

    # system + 5 recientes, y después la respuesta del asistente
    assert conv.message_count == 7
    assert conv.messages[0].role == "system"


async def test_status_is_restored_after_the_turn(providers, service):
    conv = service.create_conversation("sos un asistente")
    conv.start()

    await run_voice_turn(providers, conv, b"audio", service=service)

    assert conv.status is ConversationStatus.RECORDING
    assert conv.is_active


async def test_status_is_restored_when_a_provider_fails(service):
    class BrokenLLM(FakeLLM):
        async def generate(self, *args, **kwargs):
            raise RuntimeError("el servidor no responde")

    providers = FakeProviders(stt=FakeSTT(), llm=BrokenLLM(), tts=FakeTTS())
    conv = service.create_conversation("sos un asistente")

    with pytest.raises(RuntimeError, match="no responde"):
        await run_voice_turn(providers, conv, b"audio", service=service)

    assert conv.status is ConversationStatus.IDLE
