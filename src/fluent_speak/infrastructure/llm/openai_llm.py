"""OpenAI LLM adapter - Implements the LLMProvider port."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any

from loguru import logger

from fluent_speak.domain.port.llm_port import LLMProvider, Message

# ---------------------------------------------------------------------------
# Configuration dataclass
# ---------------------------------------------------------------------------


class OpenAIConfig:
    """Configuration for the OpenAI LLM adapter.

    Attributes:
        api_key: OpenAI API key (also read from OPENAI_API_KEY env var).
        model: Model identifier (e.g. "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo").
        base_url: Optional custom base URL (for proxy or compatible APIs).
        organization: Optional OpenAI organization ID.
    """

    def __init__(
        self,
        api_key: str = "",
        model: str = "gpt-4o",
        base_url: str | None = None,
        organization: str | None = None,
    ) -> None:
        self.api_key = api_key or _read_env("OPENAI_API_KEY", "")
        self.model = model
        self.base_url = base_url
        self.organization = organization


def _read_env(key: str, fallback: str) -> str:  # type: ignore[unused-ignore]
    """Read a value from the environment."""
    import os

    return os.getenv(key, fallback)


# ---------------------------------------------------------------------------
# OpenAI LLM Adapter
# ---------------------------------------------------------------------------


class OpenAILLM(LLMProvider):
    """OpenAI API provider implementing LLMProvider port.

    Supports both regular and streaming generation via the OpenAI Python SDK.
    """

    NAME = "openai"

    def __init__(self, config: OpenAIConfig | None = None) -> None:
        self._config = config or OpenAIConfig()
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
        """Generate a text response from the OpenAI API (non-streaming)."""
        client = self._get_client()
        model_name = model or self._config.model

        # Convert domain Message objects to OpenAI format
        api_messages = [_message_to_openai(m) for m in messages]

        extra_params: dict[str, Any] = {k: v for k, v in kwargs.items()}

        response = await client.chat.completions.create(
            model=model_name,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **extra_params,
        )

        if not response.choices:
            logger.warning("OpenAI returned empty response, returning fallback text")
            return "[OpenAI] Sin respuesta disponible"

        text = response.choices[0].message.content or "[OpenAI] Response was None"
        logger.debug(f"OpenAI generated {len(text.split())} tokens")
        return text

    async def generate_stream(
        self,
        messages: Sequence[Message],
        model: str | None = None,
        temperature: float = 0.1,
        max_tokens: int = 8192,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Generate a text response from the OpenAI API (streaming)."""
        client = self._get_client()
        model_name = model or self._config.model

        api_messages = [_message_to_openai(m) for m in messages]

        extra_params: dict[str, Any] = {k: v for k, v in kwargs.items()}

        stream = await client.chat.completions.create(
            model=model_name,
            messages=api_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            **extra_params,
        )

        full_text_parts: list[str] = []

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                delta = chunk.choices[0].delta.content
                full_text_parts.append(delta)
                yield delta

        full_text = "".join(full_text_parts)
        logger.debug(f"OpenAI streamed {len(full_text.split())} tokens")

    async def list_available_models(self) -> list[str]:
        """List models available via the OpenAI API."""
        try:
            response = await self._get_client().models.list()
        except Exception as exc:  # noqa: BLE001 - degradar a lista vacía si no hay API
            logger.warning(f"OpenAI list_available_models failed: {exc}")
            return []

        # response.data is a list of Model objects
        models = getattr(response, "data", [])
        return sorted(m.id for m in models if hasattr(m, "id"))

    # -- internal helpers ----------------------------------------------------

    def _get_client(self) -> Any:
        """Lazy-initialize the OpenAI client."""
        if self._client is None:
            try:
                from openai import AsyncOpenAI

                kwargs: dict[str, Any] = {"api_key": self._config.api_key}
                if self._config.base_url:
                    kwargs["base_url"] = self._config.base_url
                if self._config.organization:
                    kwargs["organization"] = self._config.organization

                self._client = AsyncOpenAI(**kwargs)  # type: ignore[call-arg]
            except ImportError as exc:
                raise RuntimeError(
                    "openai package is required for OpenAI LLM adapter. "
                    "Install it with: pip install openai"
                ) from exc
        return self._client


# ---------------------------------------------------------------------------
# Message conversion helpers
# ---------------------------------------------------------------------------

_SYSTEM_ROLE_MAP: dict[str, str] = {
    "system": "system",
    "user": "user",
    "assistant": "assistant",
}


def _message_to_openai(message: Message) -> dict[str, str]:  # type: ignore[unused-ignore]
    """Convert a domain Message to an OpenAI API message dict."""
    role = _SYSTEM_ROLE_MAP.get(message.role, "user")
    return {"role": role, "content": message.content}
