"""Module 3: takes text, returns audio.

No hardware —it does not play anything back, it only generates— and no state
beyond the diagnostic counters. Playing the audio is the caller's business.
"""

from __future__ import annotations

import asyncio

from fluent_speak.voice.config import VoiceConfig
from fluent_speak.voice.diagnostics import Attempt, Diagnostics
from fluent_speak.voice.engines import Engine, build
from fluent_speak.voice.models import Speech


class Voice:
    """Text to audio.

    Usage:
        v = Voice(VoiceConfig(engine="piper", voice="data/voices/daniela.onnx"))
        speech = await v.say("Hola, ¿cómo va?")
        open("out.wav", "wb").write(speech.audio)
    """

    def __init__(self, config: VoiceConfig | None = None, engine: Engine | None = None) -> None:
        self.config = config or VoiceConfig()
        self._engine = engine or build(self.config)
        self.diagnostics = Diagnostics()

    async def say(self, text: str) -> Speech:
        """Synthesise a piece of text.

        With empty text it returns empty audio instead of failing: that is the
        sensible thing to do when the reasoning model answers nothing.
        """
        if not text.strip():
            return Speech(audio=b"", format="wav")

        try:
            speech = await asyncio.to_thread(self._engine.synthesize, text)
        except Exception as exc:
            self.diagnostics.record(Attempt(len(text), 0.0, 0.0, 0.0, error=str(exc)))
            raise

        self.diagnostics.record(
            Attempt(len(text), speech.duration_s, speech.first_chunk_s, speech.elapsed_s)
        )
        return speech

    def warm_up(self) -> None:
        """Load the engine now, so the first phrase does not pay for it."""
        self._engine.load()

    @property
    def engine_name(self) -> str:
        return self._engine.name
