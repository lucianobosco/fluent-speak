"""Reasoning engines, each one behind the same protocol.

Today there is only one, Ollama over HTTP. The protocol exists anyway because it
is what lets the tests stub it out —they run with no GPU and no network— and
because adding a cloud backend later means writing another class, not touching
the module.

They all deliver the reply in chunks. That is not a luxury: module 3 can start
speaking as soon as there is one complete sentence, so waiting for the whole
reply would double the latency you actually notice.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import Any, Protocol

from fluent_speak.brain.config import BrainConfig
from fluent_speak.brain.models import Message


class Engine(Protocol):
    """The bare minimum a reasoning engine has to know how to do."""

    name: str

    def stream(self, messages: list[Message]) -> Iterator[str]:
        """Releases the reply in chunks, as it is generated."""
        ...

    def load(self) -> None:
        """Gets the engine ready. Separate so the cost can be paid when we choose to."""
        ...

    def list_models(self) -> list[str]:
        """Which models are available. Empty list if the engine is down, never an exception."""
        ...


class OllamaEngine(Engine):
    """Ollama over HTTP.

    The model lives in another container and stays loaded between calls, which
    is exactly what is needed: loading an 8B model costs seconds, and paying
    that on every turn would make the conversation useless.
    """

    name = "ollama"

    def __init__(self, config: BrainConfig | None = None) -> None:
        self._config = config or BrainConfig()
        self._cliente: Any = None

    def _get_client(self) -> Any:
        if self._cliente is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover - httpx is a core dependency
                raise RuntimeError(
                    "httpx es necesario para hablar con Ollama. Instalalo con: pip install httpx"
                ) from exc
            self._cliente = httpx.Client(
                base_url=self._config.host.rstrip("/"),
                timeout=self._config.timeout_s,
            )
        return self._cliente

    def load(self) -> None:
        """Loads the model onto the GPU without generating anything, so the first turn is free."""
        client = self._get_client()
        reply = client.post(
            "/api/generate",
            json={"model": self._config.model, "prompt": "", "stream": False},
        )
        reply.raise_for_status()

    def stream(self, messages: list[Message]) -> Iterator[str]:
        client = self._get_client()
        body = {
            "model": self._config.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": True,
            "options": {
                "temperature": self._config.temperature,
                "num_predict": self._config.max_tokens,
                "repeat_penalty": self._config.repeat_penalty,
                "repeat_last_n": self._config.repeat_last_n,
            },
        }
        # "think": false does NOT turn reasoning off in Ollama 0.32: what it does
        # is stop keeping it apart, and then the model dumps its inner monologue
        # into the reply. By omitting the field, Ollama sends it to
        # `message.thinking`, which is ignored here, and `content` stays clean.
        # Mind you: content does not start coming out until the model has
        # finished thinking, and that delay counts — which is exactly what has
        # to be measured.
        if self._config.think:
            body["think"] = True
        with client.stream("POST", "/api/chat", json=body) as reply:
            reply.raise_for_status()
            for line in reply.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(f"Ollama: {chunk['error']}")
                # Only `content`: the reasoning goes in `thinking` and is not spoken
                contenido = chunk.get("message", {}).get("content", "")
                if contenido:
                    yield contenido
                if chunk.get("done"):
                    break

    def list_models(self) -> list[str]:
        """Which models it has downloaded. Empty if it does not answer: that is not fatal."""
        try:
            reply = self._get_client().get("/api/tags")
            reply.raise_for_status()
            return sorted(m["name"] for m in reply.json().get("models", []))
        except Exception:  # noqa: BLE001 - asking what is there should not bring anything down
            return []

    def vram_mb(self) -> int:
        """How much VRAM **this** model takes up.

        Filtering by name rather than adding up whatever is loaded: Ollama keeps
        models on the GPU for a few minutes after they are used, so during a
        sweep several of them coexist and the total would say nothing about any
        of them.
        """
        try:
            reply = self._get_client().get("/api/ps")
            reply.raise_for_status()
            # Ollama returns the name with the tag attached ("phi4-mini:latest")
            # even when it was asked for without one, so names are compared
            # normalized
            wanted = _without_latest(self._config.model)
            for loaded in reply.json().get("models", []):
                names = {
                    _without_latest(loaded.get("name", "")),
                    _without_latest(loaded.get("model", "")),
                }
                if wanted in names:
                    return loaded.get("size_vram", 0) // (1024 * 1024)
            return 0
        except Exception:  # noqa: BLE001 - VRAM is informative, not critical
            return 0

    def unload(self) -> None:
        """Takes the model off the GPU. Between measurements, so they don't overlap."""
        with contextlib.suppress(Exception):
            self._get_client().post(
                "/api/generate",
                json={"model": self._config.model, "keep_alive": 0},
            )


def _without_latest(name: str) -> str:
    return name[: -len(":latest")] if name.endswith(":latest") else name


ENGINES: dict[str, type[Engine]] = {
    "ollama": OllamaEngine,
}


def build(config: BrainConfig) -> Engine:
    """Returns the engine the configuration asks for."""
    cls_ = ENGINES.get(config.engine)
    if cls_ is None:
        raise ValueError(
            f"Motor de razonamiento desconocido: {config.engine!r}. Hay: {list(ENGINES)}"
        )
    return cls_(config)
