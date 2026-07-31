"""Module 2: audio to text.

from fluent_speak.transcriber import Transcriber, TranscriberConfig

t = Transcriber(TranscriberConfig(model="large-v3-turbo", device="cuda"))
print((await t.transcribe(wav_bytes)).text)
"""

from fluent_speak.transcriber.audio import (
    RawAudio,
    apply_gain,
    duration_of_encoded,
    is_encoded,
    level,
    to_mono_16k,
)
from fluent_speak.transcriber.config import TranscriberConfig
from fluent_speak.transcriber.diagnostics import Attempt, Diagnostics
from fluent_speak.transcriber.engine import Engine, FasterWhisperEngine
from fluent_speak.transcriber.models import Segment, Transcription
from fluent_speak.transcriber.module import Transcriber

__all__ = [
    "Attempt",
    "Diagnostics",
    "Engine",
    "FasterWhisperEngine",
    "RawAudio",
    "Segment",
    "Transcriber",
    "TranscriberConfig",
    "Transcription",
    "apply_gain",
    "duration_of_encoded",
    "is_encoded",
    "level",
    "to_mono_16k",
]
