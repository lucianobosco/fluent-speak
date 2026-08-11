"""Module 3: text to audio.

from fluent_speak.voice import Voice, VoiceConfig

v = Voice(VoiceConfig(engine="piper", voice="data/voices/es_AR-daniela-high.onnx"))
speech = await v.say("Hola, ¿cómo va?")
"""

from fluent_speak.voice.config import VoiceConfig
from fluent_speak.voice.diagnostics import Attempt, Diagnostics
from fluent_speak.voice.engines import (
    ENGINES,
    EdgeEngine,
    Engine,
    PiperEngine,
    XttsEngine,
    build,
)
from fluent_speak.voice.models import Speech
from fluent_speak.voice.module import Voice
from fluent_speak.voice.wav import pcm_to_wav

__all__ = [
    "ENGINES",
    "Attempt",
    "Diagnostics",
    "EdgeEngine",
    "Engine",
    "PiperEngine",
    "Speech",
    "Voice",
    "VoiceConfig",
    "XttsEngine",
    "build",
    "pcm_to_wav",
]
