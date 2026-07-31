"""Lo que entra y lo que sale de la caja 4."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Message:
    """Un turno de la conversación.

    `role` es "system", "user" o "assistant": los tres nombres que entienden
    tanto Ollama como las APIs de la nube.
    """

    role: str
    content: str


@dataclass(frozen=True)
class Reply:
    """La respuesta del modelo y lo que costó producirla.

    Attributes:
        text: La respuesta entera.
        first_token_s: Cuánto tardó en llegar el primer trozo.
        first_sentence_s: Cuánto tardó en haber una **frase completa**. Es el
            número que manda: la caja 3 puede empezar a hablar en cuanto hay un
            punto, así que el primer token no sirve de nada por sí solo.
        elapsed_s: Total hasta tener la respuesta entera.
        tokens: Cuántos generó, si el motor lo dice.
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
