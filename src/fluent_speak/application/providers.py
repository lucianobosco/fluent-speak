"""Composition root — construye los adapters concretos a partir de la configuración.

Este es el único sitio donde el resto de la aplicación conoce implementaciones
concretas. Todo lo demás habla con los ports de `domain/port/`.

Para añadir un proveedor nuevo: impleméntalo en `infrastructure/` y regístralo
en la factory correspondiente de este módulo.
"""

from __future__ import annotations

from dataclasses import dataclass

from fluent_speak.domain.port.llm_port import LLMProvider
from fluent_speak.domain.port.stt_port import SpeechToTextProvider
from fluent_speak.domain.port.tts_port import TextToSpeechProvider
from fluent_speak.domain.port.vad_port import VoiceActivityDetector
from fluent_speak.kernel.settings import Settings
from fluent_speak.shared.logger_config import get_logger

logger = get_logger(__name__)


def build_llm(settings: Settings) -> LLMProvider:
    """Crea el proveedor LLM configurado."""
    cfg = settings.llm
    provider = cfg.provider.lower()

    if provider == "openai":
        from fluent_speak.infrastructure.llm.openai_llm import OpenAIConfig, OpenAILLM

        return OpenAILLM(OpenAIConfig(api_key=cfg.api_key, model=cfg.model or "gpt-4o"))

    if provider == "ollama":
        from fluent_speak.infrastructure.llm.ollama_llm import OllamaConfig, OllamaLLM

        return OllamaLLM(OllamaConfig(host=cfg.host, model=cfg.model or "llama3.1"))

    if provider == "groq":
        from fluent_speak.infrastructure.llm.groq_llm import GroqConfig, GroqLLM

        return GroqLLM(
            GroqConfig(api_key=cfg.api_key, model=cfg.model or "llama-3.3-70b-versatile")
        )

    raise ValueError(f"Proveedor LLM no soportado: {cfg.provider}")


def build_stt(settings: Settings) -> SpeechToTextProvider:
    """Crea el proveedor STT configurado."""
    cfg = settings.stt
    if cfg.provider.lower() in ("faster_whisper", "faster-whisper"):
        from fluent_speak.infrastructure.stt.faster_whisper_stt import (
            FasterWhisperConfig,
            FasterWhisperSTT,
        )

        return FasterWhisperSTT(
            FasterWhisperConfig(
                model_name=cfg.model or "base",
                device=cfg.device,
                compute_type=cfg.compute_type,
                language=cfg.language,
                initial_prompt=cfg.initial_prompt,
            )
        )

    raise ValueError(f"Proveedor STT no soportado: {cfg.provider}")


def build_tts(settings: Settings) -> TextToSpeechProvider:
    """Crea el proveedor TTS configurado."""
    cfg = settings.tts
    provider = cfg.provider.lower()

    if provider in ("edge_tts", "edge-tts"):
        from fluent_speak.infrastructure.tts.edge_tts_voice import (
            EdgeTTSConfig,
            EdgeTTSSynthesizer,
        )

        return EdgeTTSSynthesizer(EdgeTTSConfig(voice=cfg.voice))

    if provider in ("coqui_tts", "coqui-tts"):
        from fluent_speak.infrastructure.tts.coqui_voice import (
            CoquiTTSConfig,
            CoquiTTSSynthesizer,
        )

        # En Coqui la "voz" es un WAV de referencia para clonar, no un nombre de voz
        speaker_wav = cfg.voice if cfg.voice.endswith(".wav") else None
        if cfg.voice and speaker_wav is None:
            logger.warning(
                f"tts.voice='{cfg.voice}' no aplica a Coqui (espera un .wav de referencia); "
                "se usará el modelo por defecto"
            )
        return CoquiTTSSynthesizer(CoquiTTSConfig(speaker_wav=speaker_wav))

    raise ValueError(f"Proveedor TTS no soportado: {cfg.provider}")


def build_vad(settings: Settings) -> VoiceActivityDetector:
    """Crea el detector de actividad de voz configurado."""
    cfg = settings.vad
    if cfg.provider.lower() in ("webrtcvad", "webrtc"):
        from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD

        return WebRTCVAD(
            sensitivity=cfg.sensitivity,
            input_gain=cfg.input_gain,
            device_index=cfg.device_index,
        )

    raise ValueError(f"Proveedor VAD no soportado: {cfg.provider}")


def build_speaker_verifier(settings: Settings):
    """Crea el verificador de locutor, o None si está desactivado."""
    cfg = settings.speaker
    if not cfg.enabled:
        return None

    from fluent_speak.infrastructure.speaker.resnet_speaker import (
        ResNetSpeakerConfig,
        ResNetSpeakerVerifier,
    )

    return ResNetSpeakerVerifier(
        ResNetSpeakerConfig(
            model_path=cfg.model_path,
            reference_path=cfg.reference_path,
            threshold=cfg.threshold,
        )
    )


@dataclass
class Providers:
    """Bundle con todos los adapters ya construidos."""

    llm: LLMProvider
    stt: SpeechToTextProvider
    tts: TextToSpeechProvider

    @classmethod
    def from_settings(cls, settings: Settings) -> Providers:
        """Construye LLM + STT + TTS de una vez (el VAD se crea aparte, es opcional)."""
        logger.info(
            f"Providers: llm={settings.llm.provider} "
            f"stt={settings.stt.provider} tts={settings.tts.provider}"
        )
        return cls(
            llm=build_llm(settings),
            stt=build_stt(settings),
            tts=build_tts(settings),
        )
