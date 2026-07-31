"""Caja 4: texto a texto, con memoria.

from fluent_speak.brain import Brain, BrainConfig

cerebro = Brain(BrainConfig(model="qwen3:4b"))
respuesta = await cerebro.think("¿me escuchás?")
"""

from fluent_speak.brain.config import PROMPT_POR_DEFECTO, BrainConfig
from fluent_speak.brain.diagnostics import Attempt, Diagnostics
from fluent_speak.brain.engines import MOTORES, Engine, OllamaEngine, build
from fluent_speak.brain.models import Message, Reply
from fluent_speak.brain.module import Brain
from fluent_speak.brain.text import (
    has_emoji,
    has_markdown,
    is_speakable,
    looks_spanish,
    sentence_buffer,
    split_sentences,
)

__all__ = [
    "MOTORES",
    "PROMPT_POR_DEFECTO",
    "Attempt",
    "Brain",
    "BrainConfig",
    "Diagnostics",
    "Engine",
    "Message",
    "OllamaEngine",
    "Reply",
    "build",
    "has_emoji",
    "has_markdown",
    "is_speakable",
    "looks_spanish",
    "sentence_buffer",
    "split_sentences",
]
