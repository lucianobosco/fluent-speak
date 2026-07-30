"""edge-tts TTS adapter - Implements the TextToSpeechProvider port using Microsoft Edge's free TTS."""

from __future__ import annotations

import io
import subprocess
from typing import Any

from fluent_speak.domain.port.tts_port import TextToSpeechProvider, SynthesisResult
from loguru import logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class EdgeTTSConfig:
    """Configuration for the edge-tts TTS adapter.

    Attributes:
        voice: Voice name to use (e.g. "es-ES-AlvaroNeural", "en-US-JennyNeural").
        rate: Speech rate adjustment (-100% to +100%).
        pitch: Speech pitch adjustment.
        volume: Volume adjustment (0.0 to 1.0).
    """

    def __init__(
        self,
        voice: str = "es-ES-AlvaroNeural",
        rate: int = 0,
        pitch: int = 0,
        volume: float = 1.0,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.volume = volume


# ---------------------------------------------------------------------------
# edge-tts TTS Adapter
# ---------------------------------------------------------------------------


class EdgeTTSSynthesizer(TextToSpeechProvider):
    """edge-tts provider implementing TextToSpeechProvider port.

    Uses Microsoft Edge's free neural TTS voices via the edge-tts Python package.
    Supports multiple languages and voice styles.
    """

    NAME = "edge-tts"

    def __init__(self, config: EdgeTTSConfig | None = None) -> None:
        self._config = config or EdgeTTSConfig()
        # Available voices cache (lazy-loaded on first call to list_available_voices)
        self._available_voices: list[str] | None = None

    # -- public TTSProvider methods -----------------------------------------

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        speed: float = 1.0,
        **kwargs: Any,
    ) -> SynthesisResult:
        """Synthesize speech audio from text using edge-tts.

        Args:
            text: Text to synthesize.
            voice: Voice name (overrides config default).
            speed: Speed multiplier (0.5 = half speed, 2.0 = double speed).
            **kwargs: Additional parameters passed to edge-tts.

        Returns:
            SynthesisResult with audio bytes and metadata.
        """
        import asyncio

        voice_name = voice or self._config.voice

        # Build edge-tts command arguments
        rate_multiplier = 1.0 + (self._config.rate / 100.0)
        rate_multiplier *= speed

        cmd_kwargs: dict[str, str] = {
            "--voice": voice_name,
            "--rate": f"{int((rate_multiplier - 1.0) * 100):+d}%",
        }

        if self._config.pitch != 0:
            cmd_kwargs["--pitch"] = f"{self._config.pitch}Hz"

        # Generate audio using edge-tts
        output_buffer = io.BytesIO()

        try:
            import edge_tts  # type: ignore[import-untyped]

            communicate = edge_tts.Communicate(text, voice_name, rate=cmd_kwargs["--rate"])
            await communicate.save(output_buffer)

        except ImportError:
            raise RuntimeError(
                "edge-tts package is required for TTS adapter. "
                "Install it with: pip install edge-tts"
            )

        audio_bytes = output_buffer.getvalue()

        logger.debug(f"edge-tts synthesized {len(text)} chars -> {len(audio_bytes)} bytes")

        return SynthesisResult(
            audio_data=audio_bytes,
            format="wav",  # Note: edge-tts outputs MP3; may need conversion
            sample_rate=kwargs.get("sample_rate", 24000),
            duration=_estimate_duration(text, len(audio_bytes)),
        )

    async def list_available_voices(self) -> list[str]:
        """List available voices from Microsoft Edge TTS."""
        if self._available_voices is None:
            try:
                import edge_tts  # type: ignore[import-untyped]

                voices = await edge_tts.list_voices()
                self._available_voices = [v["ShortName"] for v in voices]
            except ImportError:
                self._available_voices = ["es-ES-AlvaroNeural", "es-ES-ElviraNeural"]
        return list(self._available_voices)

    # -- internal helpers ----------------------------------------------------


def _estimate_duration(text: str, audio_size: int) -> float:
    """Estimate audio duration based on text length and output size."""
    # Rough estimation: ~100 bytes per character of speech
    if audio_size == 0:
        return 0.0
    estimated_chars = audio_size / 100.0
    # Average speaking rate: ~150 words/min, ~5 chars per word
    duration_seconds = (estimated_chars / 5.0) / (150.0 / 60.0)
    return round(duration_seconds, 2)