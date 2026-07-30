"""edge-tts TTS adapter — implementa TextToSpeechProvider con las voces gratuitas de Edge."""

from __future__ import annotations

from typing import Any

from loguru import logger

from fluent_speak.domain.port.tts_port import SynthesisResult, TextToSpeechProvider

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
            SynthesisResult con los bytes MP3 (edge-tts siempre devuelve MP3).
        """
        try:
            import edge_tts  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "edge-tts package is required for TTS adapter. "
                "Install it with: pip install edge-tts"
            ) from exc

        voice_name = voice or self._config.voice

        # edge-tts espera porcentajes relativos: rate del config + multiplicador de speed
        rate_pct = int((1.0 + self._config.rate / 100.0) * speed * 100) - 100

        communicate_kwargs: dict[str, str] = {"rate": f"{rate_pct:+d}%"}
        if self._config.pitch != 0:
            communicate_kwargs["pitch"] = f"{self._config.pitch:+d}Hz"
        if self._config.volume != 1.0:
            communicate_kwargs["volume"] = f"{int((self._config.volume - 1.0) * 100):+d}%"

        # `save()` escribe en disco; `stream()` nos da los chunks para mantenerlo en memoria
        communicate = edge_tts.Communicate(text, voice_name, **communicate_kwargs)

        chunks: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])

        audio_bytes = b"".join(chunks)

        logger.debug(f"edge-tts synthesized {len(text)} chars -> {len(audio_bytes)} bytes")

        return SynthesisResult(
            audio_data=audio_bytes,
            format="mp3",
            sample_rate=kwargs.get("sample_rate", 24000),
            duration=_estimate_duration(len(audio_bytes)),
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


# edge-tts entrega MP3 mono de 48 kbit/s -> 6000 bytes por segundo de audio
_MP3_BYTES_PER_SECOND = 6000


def _estimate_duration(audio_size: int) -> float:
    """Estima la duración del audio a partir del tamaño del MP3 generado."""
    if audio_size == 0:
        return 0.0
    return round(audio_size / _MP3_BYTES_PER_SECOND, 2)
