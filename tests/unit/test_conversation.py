"""Tests de los modelos de dominio."""

from __future__ import annotations

from fluent_speak.domain.model.conversation import (
    Conversation,
    ConversationStatus,
    Message,
    VoiceSettings,
)


def test_message_factories_set_role():
    assert Message.system("hola").role == "system"
    assert Message.user("hola").role == "user"
    assert Message.assistant("hola").role == "assistant"


def test_is_user_only_true_for_user_messages():
    assert Message.user("hola").is_user
    assert not Message.assistant("hola").is_user


def test_message_to_dict_serializes_timestamp():
    data = Message.user("hola").to_dict()
    assert data["role"] == "user"
    assert data["content"] == "hola"
    assert "T" in data["timestamp"]  # ISO 8601


def test_conversation_ids_are_unique():
    assert Conversation().id != Conversation().id


def test_add_message_updates_count_and_last_user_message():
    conv = Conversation()
    conv.add_message(Message.system("sys"))
    conv.add_message(Message.user("primera"))
    conv.add_message(Message.assistant("respuesta"))
    conv.add_message(Message.user("segunda"))

    assert conv.message_count == 4
    assert conv.last_user_message is not None
    assert conv.last_user_message.content == "segunda"


def test_last_user_message_is_none_without_user_messages():
    conv = Conversation()
    conv.add_message(Message.system("sys"))
    assert conv.last_user_message is None


def test_start_and_stop_toggle_status():
    conv = Conversation()
    assert conv.status is ConversationStatus.IDLE
    assert not conv.is_active

    conv.start()
    assert conv.status is ConversationStatus.RECORDING
    assert conv.is_active

    conv.stop()
    assert conv.status is ConversationStatus.IDLE
    assert not conv.is_active


def test_to_dict_includes_messages_and_metadata():
    conv = Conversation()
    conv.add_message(Message.user("hola"))
    data = conv.to_dict()

    assert data["id"] == conv.id
    assert data["status"] == "idle"
    assert data["message_count"] == 1
    assert data["messages"][0]["content"] == "hola"


def test_voice_settings_defaults_to_spanish():
    assert VoiceSettings().language == "es"
    assert Conversation().voice_settings.speed == 1.0


def test_deprecated_message_module_reexports_same_class():
    from fluent_speak.domain.model.message import Message as LegacyMessage

    assert LegacyMessage is Message
