"""Dobles de los ports, compartidos por los tests de integración.

Implementan los protocolos de `domain/port/` con lo justo para verificar el
cableado, sin red, micrófono ni modelos.
"""

from __future__ import annotations

from dataclasses import dataclass

from fluent_speak.domain.port.stt_port import Transcript
from fluent_speak.domain.port.tts_port import SynthesisResult


class FakeSTT:
    def __init__(self, text: str = "cómo declaro una lista en python"):
        self.text = text
        self.calls: list[tuple[bytes, str | None]] = []

    async def transcribe(self, audio_data, sample_rate=16000, language=None, **kwargs):
        self.calls.append((audio_data, language))
        return Transcript(text=self.text, timings=[], language=language)


class FakeLLM:
    def __init__(self, response: str = "Con corchetes: mi_lista igual corchetes."):
        self.response = response
        self.seen_messages: list = []
        self.seen_model: str | None = None

    async def generate(self, messages, model=None, temperature=0.1, max_tokens=8192, **kwargs):
        self.seen_messages = list(messages)
        self.seen_model = model
        return self.response

    async def generate_stream(self, messages, model=None, **kwargs):  # pragma: no cover
        yield self.response

    async def list_available_models(self):  # pragma: no cover
        return ["fake"]


class FakeTTS:
    def __init__(self):
        self.seen_text: str | None = None
        self.seen_voice: str | None = None

    async def synthesize(self, text, voice=None, speed=1.0, **kwargs):
        self.seen_text = text
        self.seen_voice = voice
        return SynthesisResult(audio_data=b"audio-mp3", format="mp3", sample_rate=24000)


@dataclass
class FakeProviders:
    """Equivalente de `application.providers.Providers` con dobles."""

    stt: FakeSTT
    llm: FakeLLM
    tts: FakeTTS

    @classmethod
    def build(cls) -> FakeProviders:
        return cls(stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS())
