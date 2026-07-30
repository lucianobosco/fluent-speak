"""Tests del servicio de conversación."""

from __future__ import annotations

import pytest

from fluent_speak.domain.model.conversation import Message
from fluent_speak.domain.service.conversation_service import ConversationService


@pytest.fixture
def service() -> ConversationService:
    return ConversationService()


def test_create_conversation_without_system_prompt(service):
    conv = service.create_conversation()
    assert conv.messages == []


def test_create_conversation_with_system_prompt(service):
    conv = service.create_conversation("sos un asistente")
    assert conv.message_count == 1
    assert conv.messages[0].role == "system"
    assert conv.messages[0].content == "sos un asistente"


def test_add_messages_appends_in_order(service):
    conv = service.create_conversation()
    service.add_user_message(conv, "hola")
    service.add_assistant_message(conv, "qué tal")

    assert [m.role for m in conv.messages] == ["user", "assistant"]
    assert [m.content for m in conv.messages] == ["hola", "qué tal"]


def test_get_history_for_llm_keeps_only_first_system_message(service):
    conv = service.create_conversation("sys inicial")
    service.add_user_message(conv, "hola")
    conv.add_message(Message.system("sys intermedio"))
    service.add_assistant_message(conv, "respuesta")

    history = service.get_history_for_llm(conv)

    assert [m["role"] for m in history] == ["system", "user", "assistant"]
    assert history[0]["content"] == "sys inicial"


def test_truncate_is_noop_below_the_limit(service):
    conv = service.create_conversation("sys")
    for i in range(5):
        service.add_user_message(conv, f"m{i}")

    service.truncate_to_context_window(conv, max_messages=20)
    assert conv.message_count == 6


def test_truncate_keeps_system_prompt_and_latest_messages(service):
    conv = service.create_conversation("sys")
    for i in range(30):
        service.add_user_message(conv, f"m{i}")

    service.truncate_to_context_window(conv, max_messages=10)

    assert conv.message_count == 11
    assert conv.messages[0].role == "system"
    assert conv.messages[0].content == "sys"
    assert conv.messages[-1].content == "m29"
    # El system prompt no se duplica al recortar
    assert sum(1 for m in conv.messages if m.role == "system") == 1


def test_truncate_without_system_prompt_keeps_only_latest(service):
    conv = service.create_conversation()
    for i in range(15):
        service.add_user_message(conv, f"m{i}")

    service.truncate_to_context_window(conv, max_messages=5)

    assert conv.message_count == 5
    assert conv.messages[0].content == "m10"
