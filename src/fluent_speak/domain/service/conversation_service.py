"""Conversation service — gestiona el ciclo de vida de una conversación."""
from __future__ import annotations

from dataclasses import dataclass

from fluent_speak.domain.model.conversation import Conversation, Message
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=False)
class ConversationService:
    """Gestiona la lógica de negocio de las conversaciones.

    Conoce el dominio (Message, Conversation) pero NO los adapters externos.
    """

    def create_conversation(self, system_message: str | None = None) -> Conversation:
        """Crea una nueva conversación con un optional system prompt."""
        conv = Conversation()
        if system_message:
            conv.add_message(Message.system(system_message))
            logger.info(f"Conversation created (id={conv.id}) with system prompt")
        else:
            logger.info(f"Conversation created (id={conv.id})")
        return conv

    def add_user_message(self, conversation: Conversation, text: str) -> Message:
        """Agrega un mensaje de usuario a la conversación."""
        message = Message.user(text)
        conversation.add_message(message)
        logger.debug(f"Added user message to conversation {conversation.id}: {text[:50]}...")
        return message

    def add_assistant_message(self, conversation: Conversation, text: str) -> Message:
        """Agrega un mensaje del asistente a la conversación."""
        message = Message.assistant(text)
        conversation.add_message(message)
        logger.debug(f"Added assistant message to conversation {conversation.id}: {text[:50]}...")
        return message

    def get_history_for_llm(self, conversation: Conversation) -> list[dict]:
        """Devuelve el historial en formato dict para enviar al LLM.

        Omite system prompts internos (los deja solo al inicio).
        """
        messages: list[dict] = []
        seen_system = False
        for msg in conversation.messages:
            if msg.role == "system":
                # Solo incluye el primer system prompt; los internos se descartan
                if seen_system:
                    continue
                seen_system = True
            messages.append(msg.to_dict())
        return messages

    def truncate_to_context_window(
        self,
        conversation: Conversation,
        max_messages: int = 20,
    ) -> None:
        """Trunca el historial para evitar exceder la ventana de contexto.

        Mantiene el system prompt y los últimos N mensajes.
        """
        if len(conversation.messages) <= max_messages:
            return

        # Siempre mantener el primer system prompt si existe
        system_msg = None
        if (
            conversation.messages
            and conversation.messages[0].role == "system"
        ):
            system_msg = conversation.messages[0]
            messages_to_keep = [system_msg]
        else:
            messages_to_keep = []

        # Agregar los últimos max_messages mensajes
        messages_to_keep.extend(conversation.messages[-max_messages:])
        conversation.messages = messages_to_keep

        logger.info(
            f"Truncated conversation {conversation.id}: "
            f"{len(messages_to_keep)} messages kept (was {max_messages + 1}+)"
        )
