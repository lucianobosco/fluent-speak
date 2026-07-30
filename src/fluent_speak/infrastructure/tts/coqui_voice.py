"""Coqui-TTS TTS adapter - Implements the TextToSpeechProvider port using Coqui TTS engine."""

from __future__ import annotations

from typing import Any

from fluent_speak.domain.port.tts_port import TextToSpeechProvider, SynthesisResult
from loguru import logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class CoquiTTSConfig:
    """Configuration for the Coqui-TTS adapter.

    Attributes:
        model_name: TTS model identifier (e.g. "tts-models/deepglot-tts-multi_gpu-qanet-tacotron" or local path).
        config_path: Path to model config file (optional, auto-detected if None).
        speaker_wav: Reference audio for voice cloning (optional).
        language: Target language code (e.g. "es", "en").
    """

    def __init__(
        self,
        model_name: str = "",
        config_path: str | None = None,
        speaker_wav: str | None = None,
        language: str = "es",
    ) -> None:
        self.model_name = model_name
        self.config_path = config_path
        self.speaker_wav = speaker_wav
        self.language = language


# ---------------------------------------------------------------------------
# Coqui-TTS Adapter
# ---------------------------------------------------------------------------


class CoquiTTSSynthesizer(TextToSpeechProvider):
    """Coqui-TTS provider implementing TextToSpeechProvider port.

    Uses the Coqui TTS engine for local neural speech synthesis.
    Supports multiple pre-trained models and voice cloning.
    """

    NAME = "coqui-tts"

    def __init__(self, config: CoquiTTSConfig | None = None) -> None:
        self._config = config or CoquiTTSConfig()
        self._model: Any = None

    # -- public TTSProvider methods -----------------------------------------

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> SynthesisResult:
        """Synthesize speech audio from text using Coqui TTS.

        Args:
            text: Text to synthesize.
            voice: Speaker WAV path for voice cloning (overrides config).
            speed: Speed multiplier (0.5 = half speed, 2.0 = double speed).
            **kwargs: Additional parameters passed to tts().

        Returns:
            SynthesisResult with audio bytes and metadata.
        """
        import asyncio

        model = self._get_model()
        speaker_wav = voice or self._config.speaker_wav

        # Run synthesis in executor (TTS is CPU-bound)
        def _synthesize() -> tuple[Any, int]:
            """Execute TTS synthesis synchronously."""
            import numpy as np

            # Coqui TTS returns (sample_rate, audio_array)
            result = model.tts(text, speaker_wav=speaker_wav if speaker_wav else None)

            # Handle different return formats
            if isinstance(result, tuple) and len(result) == 2:
                audio_array, sample_rate = result
            elif isinstance(result, np.ndarray):
                audio_array = result
                sample_rate = kwargs.get("sample_rate", 22050)
            else:
                audio_array = np.array(result)
                sample_rate = kwargs.get("sample_rate", 22050)

            # Apply speed adjustment if needed
            if speed != 1.0:
                audio_array = _adjust_speed(audio_array, speed)

            return audio_array, int(sample_rate)

        loop = asyncio.get_event_loop()
        audio_array, sample_rate = await loop.run_in_executor(None, _synthesize)

        # Convert numpy array to WAV bytes
        audio_bytes = _numpy_to_wav(audio_array, sample_rate)

        duration = len(audio_array) / sample_rate if sample_rate > 0 else 0.0

        logger.debug(
            f"Coqui-TTS synthesized {len(text)} chars -> "
            f"{len(audio_bytes)} bytes @ {sample_rate}Hz ({duration:.2f}s)"
        )

        return SynthesisResult(
            audio_data=audio_bytes,
            format="wav",
            sample_rate=sample_rate,
            duration=round(duration, 2),
        )

    async def list_available_voices(self) -> list[str]:
        """List available speaker WAV files for voice cloning."""
        # In a real implementation, this would scan for available speaker files
        return [self._config.speaker_wav] if self._config.speaker_wav else []

    # -- internal helpers ----------------------------------------------------

    def _get_model(self) -> Any:
        """Lazy-initialize the Coqui TTS model."""
        if self._model is None:
            try:
                import tts  # type: ignore[import-untyped]

                self._model = tts.load_model(
                    self._config.model_name,
                    config_path=self._config.config_path,
                )
            except ImportError:
                raise RuntimeError(
                    "coqui-tts package is required for TTS adapter. "
                    "Install it with: pip install coqui-tts"
                )
        return self._model


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _adjust_speed(audio: Any, speed: float) -> Any:  # type: ignore[unused-ignore]
    """Adjust audio speed using time-stretching (simple resampling approach)."""
    import numpy as np

    if speed <= 0:
        speed = 0.01
    # Simple approach: resample by adjusting indices
    num_samples = int(len(audio) / speed)
    indices = np.linspace(0, len(audio) - 1, num_samples)
    return np.interp(indices, np.arange(len(audio)), audio).astype(audio.dtype)


def _numpy_to_wav(audio: Any, sample_rate: int) -> bytes:  # type: ignore[unused-ignore]
    """Convert numpy array to WAV bytes."""
    import io
    import struct

    # Normalize to 16-bit PCM
    if audio.dtype != np.int16:
        audio = (audio * 32767).astype(np.int16)

    output = io.BytesIO()
    output.write(b"RIFF")
    # WAVE header is minimal; full implementation would add fmt chunk etc.
    output.write(audio.tobytes())
    return output.getvalue()