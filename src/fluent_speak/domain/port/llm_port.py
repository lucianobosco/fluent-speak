"""Large Language Model port — define la interfaz para cualquier proveedor LLM."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import Protocol

from fluent_speak.domain.model.message import Message


class LLMProvider(Protocol):
    """Interfaz que implementan todos los proveedores de LLM.

    El core del sistema habla con este protocolo, nunca con un adapter concreto.
    Para cambiar de proveedor: crea un nuevo archivo en infrastructure/llm/
    e inyectalo en el composition root (DI container).
    """

    async def generate(
        self,
        messages: Sequence[Message],
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> str:
        """Genera una respuesta del LLM.

        Args:
            messages: Historial de mensajes (incluye system prompt).
            model: Identificador del modelo a usar.
            temperature: Creatividad de la respuesta (0=preciso, 1=creativo).
            max_tokens: Tokens máximos en la respuesta.

        Returns:
            Texto generado por el LLM.
        """
        ...

    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str,
        temperature: float = 0.1,
        max_tokens: int = 8192,
    ) -> AsyncIterator[str]:
        """Genera una respuesta del LLM de forma streaming.

        Args:
            messages: Historial de mensajes (incluye system prompt).
            model: Identificador del modelo a usar.
            temperature: Creatividad de la respuesta (0=preciso, 1=creativo).
            max_tokens: Tokens máximos en la respuesta.

        Yields:
            Fragmentos de texto conforme se van generando.
        """
        ...

    @abstractmethod
    async def list_available_models(self) -> list[str]:
        """Devuelve los modelos disponibles en este proveedor."""
        ...
