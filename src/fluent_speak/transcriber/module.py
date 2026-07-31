"""Module 2: it takes audio and gives back text.

No hardware and no conversation state. The only thing it keeps are diagnostic
counters, which do not change what it returns.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fluent_speak.transcriber.audio import (
    RawAudio,
    duration_of_encoded,
    is_encoded,
    to_mono_16k,
)
from fluent_speak.transcriber.config import TranscriberConfig
from fluent_speak.transcriber.diagnostics import Attempt, Diagnostics
from fluent_speak.transcriber.engine import Engine, FasterWhisperEngine
from fluent_speak.transcriber.models import Transcription

SAMPLE_RATE = 16000


class Transcriber:
    """Audio to text.

    It accepts both already encoded files (WAV, MP3, Ogg…) and raw PCM, because
    whoever is recording cannot always hand over 16 kHz mono: hardly any ALSA
    device opens that way.

    Usage:
        t = Transcriber()
        r = await t.transcribe(open("frase.wav", "rb").read())
        print(r.text)
    """

    def __init__(
        self,
        config: TranscriberConfig | None = None,
        engine: Engine | None = None,
    ) -> None:
        self.config = config or TranscriberConfig()
        self._engine = engine or FasterWhisperEngine(self.config)
        self.diagnostics = Diagnostics()

    async def transcribe(
        self,
        audio: bytes | RawAudio,
        language: str | None = None,
    ) -> Transcription:
        """Transcribe one complete piece of audio.

        Args:
            audio: The bytes of an audio file, or a RawAudio when it is raw PCM
                and the format it comes in has to be stated.
            language: Language forced for this call. None uses the one in the config.

        Returns:
            The transcription, empty if nothing was recognised.
        """
        idioma = language if language is not None else self.config.language
        started = time.monotonic()

        try:
            entry, duracion = self._preparar(audio)
            segmentos, detectado = await asyncio.to_thread(self._engine.transcribe, entry, idioma)
        except Exception as exc:
            self.diagnostics.record(Attempt(0.0, time.monotonic() - started, "", error=str(exc)))
            raise

        elapsed = time.monotonic() - started
        text = "".join(s.text for s in segmentos).strip()

        self.diagnostics.record(Attempt(duracion, elapsed, text, language=detectado or idioma))
        return Transcription(
            text=text,
            segments=segmentos,
            language=detectado or idioma,
            audio_duration_s=duracion,
            elapsed_s=elapsed,
        )

    def warm_up(self) -> None:
        """Load the model now, so the first transcription does not pay for it."""
        if isinstance(self._engine, FasterWhisperEngine):
            self._engine.load()

    # -- internal --------------------------------------------------------------

    def _preparar(self, audio: bytes | RawAudio) -> tuple[Any, float]:
        """Leave the audio the way the engine wants it and work out its duration.

        Encoded files are passed straight through: faster-whisper decodes them
        with ffmpeg, which saves one conversion.
        """
        import io

        import numpy as np

        if isinstance(audio, bytes):
            if is_encoded(audio):
                # Passed straight through: faster-whisper decodes it with ffmpeg
                # and one conversion is saved
                return io.BytesIO(audio), duration_of_encoded(audio)
            audio = RawAudio(audio)

        pcm = to_mono_16k(audio)
        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return samples, len(samples) / SAMPLE_RATE
