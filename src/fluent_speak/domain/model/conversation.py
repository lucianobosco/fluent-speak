from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum


class ConversationStatus(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    PROCESSING = "processing"
    SPEAKING = "speaking"


@dataclass(frozen=False)
class Message:
    """Representa un mensaje en una conversación."""

    role: str  # "system", "user", "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def is_user(self) -> bool:
        return self.role == "user"

    @classmethod
    def system(cls, content: str) -> Message:
        return cls(role="system", content=content)

    @classmethod
    def user(cls, content: str) -> Message:
        return cls(role="user", content=content)

    @classmethod
    def assistant(cls, content: str) -> Message:
        return cls(role="assistant", content=content)

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class VoiceSettings:
    """Configuración de voz para una conversación."""

    language: str = "es"
    speed: float = 1.0
    speaker_wav: str | None = None


@dataclass(frozen=False)
class Conversation:
    """Una conversación activa con historial de mensajes."""

    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    messages: list[Message] = field(default_factory=list)
    status: ConversationStatus = ConversationStatus.IDLE
    created_at: datetime = field(default_factory=datetime.now)
    is_active: bool = False
    voice_settings: VoiceSettings = field(default_factory=VoiceSettings)

    def add_message(self, message: Message) -> None:
        """Agrega un mensaje al historial."""
        self.messages.append(message)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def last_user_message(self) -> Message | None:
        for msg in reversed(self.messages):
            if msg.is_user:
                return msg
        return None

    def start(self) -> None:
        self.status = ConversationStatus.RECORDING
        self.is_active = True

    def stop(self) -> None:
        self.status = ConversationStatus.IDLE
        self.is_active = False

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "status": self.status.value,
            "is_active": self.is_active,
            "message_count": self.message_count,
            "created_at": self.created_at.isoformat(),
            "messages": [m.to_dict() for m in self.messages],
        }
