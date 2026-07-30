"""Groq LLM adapter - Implements the LLMProvider port for Groq API."""

from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator, Sequence

from fluent_speak.domain.port.llm_port import LLMProvider, Message
from loguru import logger

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class GroqConfig:
    """Configuration for the Groq LLM adapter.

    Attributes:
        api_key: Groq API key (also read from GROQ_API_KEY env var).
        model: Model identifier (e.g. "llama3-70b-8192", "mixtral-8x7b-32768").
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "llama3-70b-8192",
    ) -> None:
        self.api_key = api_key or _read_env("GROQ_API_KEY", "")
        self.model = model


def _read_env(key: str, fallback: str) -> str:  # type: ignore[unused-ignore]
    """Read a value from the environment."""
    import os

    return os.getenv(key, fallback)


# ---------------------------------------------------------------------------
# Groq LLM Adapter
# ---------------------------------------------------------------------------


class GroqLLM(LLMProvider):
    """Groq API provider implementing LLMProvider port.

    Groq uses the OpenAI-compatible API endpoint, so we can reuse
    similar patterns as OpenAILLM but with a different base_url.
    """

    NAME = "groq"

    def __init__(self, config: GroqConfig | None = None) -> None:
        self._config = config or GroqConfig()
        self._client: Any | None = None

    # -- public LLMProvider methods -----------------------------------------

    async def generate(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> str:
        """Generate a text response via Groq API (non-streaming)."""
        client = self._get_client()
        model_name = model or self._config.model

        api_messages = [_message_to_openai(m) for m in messages]

        extra_params: dict[str, Any] = {k: v for k, v in kwargs.items()}

        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model=model_name,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **extra_params,
            ),
        )

        if not response.choices:
            logger.warning("Groq returned empty response")
            return "[Groq] Sin respuesta disponible"

        text = response.choices[0].message.content or "[Groq] Response was None"
        logger.debug(f"Groq generated {len(text.split())} tokens")
        return text

    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Generate a text response via Groq API (streaming)."""
        client = self._get_client()
        model_name = model or self._config.model

        api_messages = [_message_to_openai(m) for m in messages]

        extra_params: dict[str, Any] = {k: v for k, v in kwargs.items()}

        response = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: client.chat.completions.create(
                model=model_name,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **extra_params,
            ),
        )

        full_text_parts: list[str] = []

        async for chunk in response:  # type: ignore[union-attr]
            if chunk.choices and chunk.choices[0].delta.content:  # type: ignore[union-attr]
                delta = chunk.choices[0].delta.content  # type: ignore[union-attr]
                full_text_parts.append(delta)
                yield delta

        full_text = "".join(full_text_parts)
        logger.debug(f"Groq streamed {len(full_text.split())} tokens")

    async def list_available_models(self) -> list[str]:
        """List models available via the Groq API."""
        import httpx

        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {self._config.api_key}"}

        async with httpx.AsyncClient() as client:
            response = await client.get(url, headers=headers)
            response.raise_for_status()
            data = response.json()
            models = data.get("data", [])
            return [m.get("id", "") for m in models if isinstance(m, dict)]

    # -- internal helpers ----------------------------------------------------

    def _get_client(self) -> Any:
        """Lazy-initialize the Groq client (OpenAI-compatible)."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI

                self._client = AsyncOpenAI(  # type: ignore[call-arg]
                    api_key=self._config.api_key,
                    base_url="https://api.groq.com/openai/v1",
                )
            except ImportError:
                raise RuntimeError(
                    "openai package is required for Groq LLM adapter. "
                    "Install it with: pip install openai"
                )
        return self._client


# ---------------------------------------------------------------------------
# Message conversion helpers
# ---------------------------------------------------------------------------


def _message_to_openai(message: Message) -> dict[str, str]:  # type: ignore[unused-ignore]
    """Convert a domain Message to an OpenAI-compatible API message dict."""
    role_map: dict[str, str] = {
        "system": "system",
        "user": "user",
        "assistant": "assistant",
    }
    role = role_map.get(message.role, "user")
    return {"role": role, "content": message.content}