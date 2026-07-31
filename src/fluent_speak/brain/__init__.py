"""Module 4: text in, text out, with memory.

from fluent_speak.brain import Brain, BrainConfig

brain = Brain(BrainConfig(model="qwen3:4b"))
reply = await brain.think("¿me escuchás?")
"""

from fluent_speak.brain.config import DEFAULT_SYSTEM_PROMPT, BrainConfig
from fluent_speak.brain.diagnostics import Attempt, Diagnostics
from fluent_speak.brain.engines import ENGINES, Engine, OllamaEngine, build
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
    "DEFAULT_SYSTEM_PROMPT",
    "ENGINES",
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
