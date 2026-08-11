"""Transcription engine on top of faster-whisper.

Isolated behind a protocol so it can be swapped out or stubbed in the tests
without touching the rest of the module.
"""

from __future__ import annotations

from typing import Any, Protocol

from fluent_speak.transcriber.config import TranscriberConfig
from fluent_speak.transcriber.models import Segment


class Engine(Protocol):
    """The bare minimum a transcription engine has to know how to do."""

    def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Segment], str | None]:
        """Transcribe already normalised audio.

        Args:
            pcm: float32 in [-1, 1] at 16 kHz.
            language: Forced language, or None to detect it.

        Returns:
            The segments and the detected language.
        """
        ...


class FasterWhisperEngine(Engine):
    """faster-whisper, which uses CTranslate2 and runs on CPU or GPU.

    The model is loaded on the first transcription, not on construction: that
    way the object can be created anywhere without paying seconds or memory.
    """

    def __init__(self, config: TranscriberConfig | None = None) -> None:
        self._config = config or TranscriberConfig()
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model. Handy for paying the cost whenever you choose to."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is needed to transcribe. It is a core dependency, "
                "so this means a broken install: pip install -e ."
            ) from exc

        self._model = WhisperModel(
            self._config.model,
            device=self._config.device,
            compute_type=self._config.compute_type,
        )

    def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Segment], str | None]:
        self.load()

        options: dict[str, Any] = {
            "language": language,
            "beam_size": self._config.beam_size,
            # The three defences against hallucinations over noise. On silence
            # Whisper does not return empty: it blurts out learned filler words.
            "vad_filter": self._config.vad_filter,
            "condition_on_previous_text": self._config.condition_on_previous_text,
            "no_speech_threshold": self._config.no_speech_threshold,
        }
        if self._config.initial_prompt:
            options["initial_prompt"] = self._config.initial_prompt

        segments, info = self._model.transcribe(pcm, **options)

        # `segments` is lazy: consuming it is what triggers the inference
        result = [
            Segment(
                start=float(s.start),
                end=float(s.end),
                text=s.text,
                no_speech_prob=float(getattr(s, "no_speech_prob", 0.0)),
            )
            for s in segments
        ]
        return result, getattr(info, "language", None)
