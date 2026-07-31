"""Tests del composition root.

Los adapters importan sus dependencias pesadas de forma perezosa, así que se
pueden construir sin tener instalados torch, edge-tts ni webrtcvad.
"""

from __future__ import annotations

import pytest

from fluent_speak.application.providers import (
    Providers,
    build_llm,
    build_stt,
    build_tts,
    build_vad,
)
from fluent_speak.infrastructure.llm.groq_llm import GroqLLM
from fluent_speak.infrastructure.llm.ollama_llm import OllamaLLM
from fluent_speak.infrastructure.llm.openai_llm import OpenAILLM
from fluent_speak.infrastructure.stt.faster_whisper_stt import FasterWhisperSTT
from fluent_speak.infrastructure.tts.coqui_voice import CoquiTTSSynthesizer
from fluent_speak.infrastructure.tts.edge_tts_voice import EdgeTTSSynthesizer
from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD
from fluent_speak.kernel.settings import Settings


@pytest.mark.parametrize(
    ("provider", "expected"),
    [("openai", OpenAILLM), ("ollama", OllamaLLM), ("groq", GroqLLM)],
)
def test_build_llm_returns_the_configured_adapter(provider, expected):
    settings = Settings()
    settings.llm.provider = provider

    assert isinstance(build_llm(settings), expected)


def test_build_llm_rejects_unknown_provider():
    settings = Settings()
    settings.llm.provider = "inventado"

    with pytest.raises(ValueError, match="inventado"):
        build_llm(settings)


def test_build_stt_passes_the_model_name_through():
    settings = Settings()
    settings.stt.model = "small"

    stt = build_stt(settings)

    assert isinstance(stt, FasterWhisperSTT)
    assert stt._config.model_name == "small"


def test_build_tts_edge_uses_the_configured_voice():
    settings = Settings()
    settings.tts.voice = "es-AR-TomasNeural"

    tts = build_tts(settings)

    assert isinstance(tts, EdgeTTSSynthesizer)
    assert tts._config.voice == "es-AR-TomasNeural"


def test_build_tts_coqui_only_takes_a_wav_as_voice():
    settings = Settings()
    settings.tts.provider = "coqui_tts"
    settings.tts.voice = "es-ES-AlvaroNeural"  # nombre de voz de edge, no aplica

    tts = build_tts(settings)

    assert isinstance(tts, CoquiTTSSynthesizer)
    assert tts._config.speaker_wav is None


def test_build_tts_coqui_accepts_a_reference_wav():
    settings = Settings()
    settings.tts.provider = "coqui_tts"
    settings.tts.voice = "/audio/mi-voz.wav"

    assert build_tts(settings)._config.speaker_wav == "/audio/mi-voz.wav"


def test_build_vad_applies_sensitivity():
    settings = Settings()
    settings.vad.sensitivity = 3

    vad = build_vad(settings)

    assert isinstance(vad, WebRTCVAD)
    assert vad._sensitivity == 3


def test_providers_bundle_builds_the_three_adapters():
    providers = Providers.from_settings(Settings())

    assert isinstance(providers.llm, OllamaLLM)
    assert isinstance(providers.stt, FasterWhisperSTT)
    assert isinstance(providers.tts, EdgeTTSSynthesizer)


def test_the_same_configuration_reuses_the_loaded_adapters():
    """Reconstruirlos volvía a subir XTTS y Whisper a la GPU en cada conversación."""
    settings = Settings()

    primero = Providers.from_settings(settings)
    segundo = Providers.from_settings(Settings())

    assert segundo is primero
    assert segundo.stt is primero.stt


def test_changing_the_model_rebuilds_them():
    settings = Settings()
    primero = Providers.from_settings(settings)

    otro = Settings()
    otro.stt.model = "tiny"

    assert Providers.from_settings(otro) is not primero
