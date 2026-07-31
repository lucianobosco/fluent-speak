"""What goes into and what comes out of module 4."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    """One turn of the conversation.

    `role` is "system", "user" or "assistant": the three names understood by
    both Ollama and the cloud APIs.
    """

    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    """The model's reply and what it cost to produce it.

    Attributes:
        text: The whole reply.
        first_token_s: How long the first chunk took to arrive.
        first_sentence_s: How long it took until there was one **complete
            sentence**. This is the number that matters: module 3 can start
            speaking as soon as there is a full stop, so the first token is
            worth nothing on its own.
        elapsed_s: Total time until the whole reply is in.
        tokens: How many it generated, if the engine says so.
    """

    text: str
    first_token_s: float = 0.0
    first_sentence_s: float = 0.0
    elapsed_s: float = 0.0
    tokens: int = 0

    @property
    def tokens_per_s(self) -> float:
        return self.tokens / self.elapsed_s if self.elapsed_s and self.tokens else 0.0

    @property
    def empty(self) -> bool:
        return not self.text.strip()
