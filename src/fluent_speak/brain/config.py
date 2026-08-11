"""Module 4 configuration. Its own, so the module can be used on its own too."""

from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# What we ask of the model. It lives here and not in the engine because it does
# not depend on who does the reasoning: it holds just as well for a local Qwen
# as for the Claude API.
#
# Every line answers to something that breaks a spoken conversation: bullets and
# markdown cannot be pronounced, long answers talk over whoever asked, and code
# identifiers come out unreadable through the speaker.
DEFAULT_SYSTEM_PROMPT = """\
Sos un compañero de programación y estás hablando por voz, no escribiendo.

Contestá en castellano rioplatense, de vos, en tres frases como mucho.
Nunca uses markdown, viñetas, numeraciones, bloques de código ni emojis:
todo lo que digas se va a pronunciar en voz alta tal cual.
Si tenés que nombrar código, decilo como lo dirías hablando.
Si no entendés algo, preguntá en una frase en vez de inventar.
Lo que te llega viene de un transcriptor y puede traer palabras mal: deducí
por contexto y seguí, no te quedes en el error.\
"""


@dataclass
class BrainConfig:
    """Which model reasons, how we talk to it and how much it remembers.

    Attributes:
        engine: "ollama" (local, over HTTP). Ready to take a cloud backend
            without touching the module.
        model: Name of the model inside the engine. The default came out of the
            sweep; see RESULTS.md.
        host: Where the engine listens. The OLLAMA_HOST variable wins over this,
            which is how the container points at the compose service.
        temperature: How far it strays from the most likely token.
        max_tokens: Ceiling for the reply. Deliberately generous even though we
            ask for three sentences: reasoning models spend part of the budget
            thinking, and with a tight cap they would come back with an empty
            reply.
        history_turns: How many exchanges it remembers. Trimmed oldest first;
            the system prompt is never touched.
        timeout_s: How long to wait for the engine before giving it up for lost.
        repeat_penalty: How hard it punishes repeating what was already said.
            Above 1 it steers away from what it just spoke, and it is the lever
            that breaks the loop of two models paraphrasing each other.
        repeat_last_n: How many tokens back it looks to apply that penalty.
        think: Explicitly ask for reasoning mode. Off: it cannot be disabled
            from here —models that think, think— but at least their monologue
            goes to a separate field instead of into the reply.
        system_prompt: What we ask of it. See DEFAULT_SYSTEM_PROMPT.
    """

    engine: str = "ollama"
    model: str = "llama3.1:8b"
    host: str = "http://ollama:11434"
    temperature: float = 0.6
    max_tokens: int = 400
    history_turns: int = 8
    timeout_s: float = 60.0
    repeat_penalty: float = 1.2
    repeat_last_n: int = 512
    think: bool = False
    system_prompt: str = field(default=DEFAULT_SYSTEM_PROMPT)

    def __post_init__(self) -> None:
        # env > file > default, same as in the other modules
        self.host = os.getenv("OLLAMA_HOST") or self.host

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BrainConfig:
        """Builds while ignoring unknown keys, so old TOML files don't break."""
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in known})

    @classmethod
    def load(cls, path: str | Path) -> BrainConfig:
        """Reads a TOML with a [brain] section, or its root."""
        target = Path(path)
        if not target.is_file():
            return cls()
        with target.open("rb") as fh:
            raw = tomllib.load(fh)
        return cls.from_dict(raw.get("brain", raw))
