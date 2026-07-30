"""faster-whisper STT adapter - Implements the SpeechRecognitionProvider port."""

from __future__ import annotations

import io
from typing import Any

from fluent_speak.domain.port.stt_port import SpeechToTextProvider, Transcript
from loguru import logger


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class FasterWhisperConfig:
    """Configuration for the faster-whisper STT adapter.

    Attributes:
        model_name: Model identifier (e.g. "tiny", "base", "small", "medium", "large-v3").
        device: Computation device ("cuda" or "cpu").
        compute_type: Compute type for GPU/CPU.
        num_workers: Number of worker threads for processing.
        language: Forced source language (None = auto-detect).
    """

    def __init__(
        self,
        model_name: str = "medium",
        device: str = "cuda",
        compute_type: str = "auto",
        num_workers: int = 1,
        language: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.num_workers = num_workers
        self.language = language


# ---------------------------------------------------------------------------
# faster-whisper STT Adapter
# ---------------------------------------------------------------------------


class FasterWhisperSTT(SpeechToTextProvider):
    """faster-whisper provider implementing SpeechRecognitionProvider port.

    Uses the whisper.cpp implementation in C for fast speech-to-text.
    Supports both CPU and GPU inference with the Whisper model family.
    """

    NAME = "faster-whisper"

    def __init__(self, config: FasterWhisperConfig | None = None) -> None:
        self._config = config or FasterWhisperConfig()
        self._model: Any = None

    # -- public STTProvider methods -----------------------------------------

    async def transcribe(
        self,
        audio_data: bytes,
        sample_rate: int = 16000,
        language: str | None = None,
        **kwargs: Any,
    ) -> Transcript:
        """Transcribe audio data to text using faster-whisper.

        Args:
            audio_data: Raw PCM audio bytes (must be mono, 16-bit).
            sample_rate: Sample rate of the input audio.
            language: Source language code (e.g. "es", "en"). None for auto-detect.
            **kwargs: Additional parameters passed to transcribe().

        Returns:
            Transcript with text and timing information.
        """
        model = self._get_model()

        # Process audio from bytes to a file-like object
        audio_file = io.BytesIO(audio_data)
        audio_file.seek(0)

        # Run transcription (wrap in executor since it's CPU-bound)
        import asyncio

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: model.transcribe(
                audio_file,
                language=language or self._config.language,
                device=self._config.device,
                compute_type=self._config.compute_type,
                **kwargs,
            ),
        )

        # result is a TranscribedSegment with word_timestamps support
        text: str = getattr(result, "text", "") or ""
        segments = getattr(result, "segments", []) or []

        # Build timing information from segments
        timings = _build_timings(segments)

        logger.debug(
            f"Whisper transcribed {len(audio_data)} bytes -> "
            f"'{text[:60]}...' ({len(timings)} segments)"
        )

        return Transcript(
            text=text.strip(),
            timings=timings,
            language=getattr(result, "language", None) and getattr(result, "language").code,
        )

    # -- internal helpers ----------------------------------------------------

    def _get_model(self) -> Any:
        """Lazy-initialize the faster-whisper model."""
        if self._model is None:
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self._config.model_name,
                    device=self._config.device,
                    compute_type=self._config.compute_type,
                    num_workers=self._config.num_workers,
                )
            except ImportError:  # pragma: no cover
                raise RuntimeError(
                    "faster-whisper package is required for STT adapter. "
                    "Install it with: pip install faster-whisper"
                )
        return self._model


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _build_timings(segments: list[Any]) -> list[dict[str, Any]]:  # type: ignore[unused-ignore]
    """Build timing dicts from whisper segments."""
    timings: list[dict[str, Any]] = []
    for seg in segments:
        if hasattr(seg, "start") and hasattr(seg, "end"):
            timings.append(
                {
                    "start": float(seg.start),
                    "end": float(seg.end),
                    "text": getattr(seg, "text", ""),
                }
            )
    return timings