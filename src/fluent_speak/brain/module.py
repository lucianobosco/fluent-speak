"""Module 4: it takes text and gives back text.

It is the only one of the three with state: it remembers what was said before.
That history belongs to it and is not shared, which is what makes it possible to
have two different brains talking to each other over the same engine.

It knows nothing about audio. What reaches it is already text, and what it
returns will be spoken by someone else.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from fluent_speak.brain.config import BrainConfig
from fluent_speak.brain.diagnostics import Attempt, Diagnostics
from fluent_speak.brain.engines import Engine, build
from fluent_speak.brain.models import Message, Reply
from fluent_speak.brain.text import sentence_buffer, split_sentences

_END = object()  # sentinel that closes the producer's queue


class Brain:
    """Text to text, with memory.

    Usage:
        brain = Brain(BrainConfig(model="qwen3:4b"))
        reply = await brain.think("¿me escuchás?")

        # or, to start speaking while it is still writing:
        async for phrase in brain.think_aloud("contame algo"):
            await voice.say(phrase)
    """

    def __init__(self, config: BrainConfig | None = None, engine: Engine | None = None) -> None:
        self.config = config or BrainConfig()
        self._engine = engine or build(self.config)
        self.diagnostics = Diagnostics()
        self.history: list[Message] = []

    async def think(self, text: str) -> Reply:
        """Answers one turn, in full.

        With empty text it returns an empty reply instead of failing: that is
        the reasonable thing to do when the transcriber understood nothing.
        """
        if not text.strip():
            return Reply(text="")

        messages = self._compose(text)
        try:
            reply = await asyncio.to_thread(self._collect, messages)
        except Exception as exc:
            self.diagnostics.record(Attempt(len(text), 0, 0.0, 0.0, error=str(exc)))
            raise

        self._remember(text, reply.text)
        self.diagnostics.record(
            Attempt(
                len(text),
                len(reply.text),
                reply.first_sentence_s,
                reply.elapsed_s,
                reply.tokens,
            )
        )
        return reply

    async def think_aloud(self, text: str) -> AsyncIterator[str]:
        """Releases whole sentences as it writes them, so speaking can start early.

        This is the form that matters in a conversation: the first sentence
        comes out long before the last one, and module 3 can get going with it.
        """
        if not text.strip():
            return

        messages = self._compose(text)
        queue: asyncio.Queue[Any] = asyncio.Queue()
        loop = asyncio.get_running_loop()
        started = time.monotonic()

        def produce() -> None:
            feed = sentence_buffer()
            try:
                for chunk in self._engine.stream(messages):
                    for phrase in feed(chunk):
                        loop.call_soon_threadsafe(queue.put_nowait, phrase)
                for phrase in feed(None):
                    loop.call_soon_threadsafe(queue.put_nowait, phrase)
            except Exception as exc:  # noqa: BLE001 - travels through the queue, re-raised outside
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _END)

        task = asyncio.create_task(asyncio.to_thread(produce))
        spoken: list[str] = []
        first = 0.0
        try:
            while True:
                item = await queue.get()
                if item is _END:
                    break
                if isinstance(item, Exception):
                    self.diagnostics.record(Attempt(len(text), 0, 0.0, 0.0, error=str(item)))
                    raise item
                if not spoken:
                    first = time.monotonic() - started
                spoken.append(item)
                yield item
        finally:
            await task

        full_text = " ".join(spoken)
        self._remember(text, full_text)
        self.diagnostics.record(
            Attempt(len(text), len(full_text), first, time.monotonic() - started)
        )

    def _collect(self, messages: list[Message]) -> Reply:
        """Consumes the whole stream while measuring the two timings that matter."""
        started = time.monotonic()
        first_token = 0.0
        first_sentence = 0.0
        chunks: list[str] = []
        feed = sentence_buffer()

        for chunk in self._engine.stream(messages):
            if not chunks:
                first_token = time.monotonic() - started
            chunks.append(chunk)
            if not first_sentence and feed(chunk):
                first_sentence = time.monotonic() - started

        text = "".join(chunks).strip()
        elapsed = time.monotonic() - started
        # If it never closed a single sentence, the whole reply is the sentence
        if not first_sentence:
            first_sentence = elapsed

        return Reply(
            text=text,
            first_token_s=first_token,
            first_sentence_s=first_sentence,
            elapsed_s=elapsed,
            tokens=_approximate_tokens(text),
        )

    def _compose(self, text: str) -> list[Message]:
        """The system prompt, what is remembered and the new turn."""
        return [
            Message("system", self.config.system_prompt),
            *self.history,
            Message("user", text),
        ]

    def _remember(self, question: str, reply: str) -> None:
        """Stores the turn and trims the oldest ones.

        The system prompt is not part of the history, so trimming can never make
        the model forget how it is supposed to answer.
        """
        self.history.append(Message("user", question))
        self.history.append(Message("assistant", reply))
        excess = len(self.history) - self.config.history_turns * 2
        if excess > 0:
            del self.history[:excess]

    def forget(self) -> None:
        """Starts a new conversation without touching the configuration."""
        self.history.clear()

    def warm_up(self) -> None:
        """Loads the model now, so the first turn does not pay for it."""
        self._engine.load()

    @property
    def engine_name(self) -> str:
        return self._engine.name


def _approximate_tokens(text: str) -> int:
    """Rough token count, so we do not depend on the engine reporting one.

    It is good enough to compare models against each other, which is all that is
    asked of it.
    """
    return len(split_sentences(text)) + len(text.split())
