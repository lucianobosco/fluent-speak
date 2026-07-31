"""faster-whisper STT adapter - Implements the SpeechToTextProvider port."""

from __future__ import annotations

import io
from typing import Any

from loguru import logger

from fluent_speak.domain.port.stt_port import SpeechToTextProvider, Transcript

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class FasterWhisperConfig:
    """Configuration for the faster-whisper STT adapter.

    Attributes:
        model_name: Model identifier (e.g. "tiny", "base", "small", "medium", "large-v3").
        device: Computation device ("auto", "cuda" or "cpu").
        compute_type: Compute type for GPU/CPU.
        num_workers: Number of worker threads for processing.
        language: Forced source language (None = auto-detect).
        initial_prompt: Vocabulario del dominio para orientar la transcripción.
    """

    def __init__(
        self,
        model_name: str = "base",
        device: str = "auto",
        compute_type: str = "auto",
        num_workers: int = 1,
        language: str | None = None,
        initial_prompt: str = "",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.compute_type = compute_type
        self.num_workers = num_workers
        self.language = language
        self.initial_prompt = initial_prompt


# ---------------------------------------------------------------------------
# faster-whisper STT Adapter
# ---------------------------------------------------------------------------


class FasterWhisperSTT(SpeechToTextProvider):
    """faster-whisper provider implementing SpeechToTextProvider port.

    Usa CTranslate2 para inferencia rápida del modelo Whisper.
    Soporta CPU y GPU (device="auto" elige el disponible).
    """

    NAME = "faster-whisper"

    def __init__(self, config: FasterWhisperConfig | None = None) -> None:
        self._config = config or FasterWhisperConfig()
        self._model: Any = None

    # -- public SpeechToTextProvider methods --------------------------------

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
        audio = _prepare_audio(audio_data, sample_rate)

        # faster-whisper es CPU/GPU-bound y síncrono: lo movemos a un executor
        import asyncio

        # Whisper sobre ruido no devuelve vacío: alucina muletillas que tiene
        # sobreaprendidas. Estos tres ajustes son la defensa estándar.
        opciones: dict[str, Any] = {
            # VAD interno (Silero): recorta lo que no sea voz antes de transcribir
            "vad_filter": True,
            # Sin esto, una alucinación se realimenta en las siguientes
            "condition_on_previous_text": False,
            # Descarta segmentos que el propio modelo cree que no son habla
            "no_speech_threshold": 0.6,
        }
        if self._config.initial_prompt:
            # Vocabulario del dominio: evita que "Python" acabe siendo "país"
            opciones["initial_prompt"] = self._config.initial_prompt
        opciones.update(kwargs)

        loop = asyncio.get_running_loop()
        segments, info = await loop.run_in_executor(
            None,
            lambda: model.transcribe(
                audio,
                language=language or self._config.language,
                **opciones,
            ),
        )

        # `segments` es un generador perezoso: consumirlo dispara la inferencia real,
        # así que también lo hacemos fuera del event loop.
        segment_list = await loop.run_in_executor(None, list, segments)

        text = "".join(getattr(seg, "text", "") for seg in segment_list)
        timings = _build_timings(segment_list)

        logger.debug(
            f"Whisper transcribed {len(audio_data)} bytes -> "
            f"'{text[:60]}...' ({len(timings)} segments)"
        )

        return Transcript(
            text=text.strip(),
            timings=timings,
            language=getattr(info, "language", None),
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
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "faster-whisper package is required for STT adapter. "
                    "Install it with: pip install faster-whisper"
                ) from exc
        return self._model


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _is_encoded_audio(data: bytes) -> bool:
    """Detecta si los bytes son un fichero de audio en vez de PCM crudo."""
    if data[:4] in (b"RIFF", b"OggS", b"fLaC", b"\x1aE\xdf\xa3"):  # wav, ogg, flac, webm
        return True
    if data[:3] == b"ID3":  # mp3 con etiqueta
        return True
    # mp3 sin etiqueta: sincronismo de trama MPEG (11 bits a 1). edge-tts devuelve
    # exactamente esto, y sin la comprobación se interpretaba como PCM y se
    # transcribía ruido.
    return len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0


def _prepare_audio(audio_data: bytes, sample_rate: int) -> Any:
    """Adapta los bytes de entrada a algo que faster-whisper sepa leer.

    Acepta tanto PCM crudo (el contrato del port) como un fichero de audio ya
    codificado (p.ej. el WAV que devuelve `st.audio_input`), porque ambos llegan
    aquí según el camino de entrada.
    """
    # Ficheros codificados los decodifica faster-whisper vía av/ffmpeg
    if _is_encoded_audio(audio_data):
        return io.BytesIO(audio_data)

    # PCM crudo 16-bit signed LE -> float32 normalizado en [-1, 1]
    import numpy as np

    if sample_rate != 16000:
        logger.warning(f"Audio PCM a {sample_rate}Hz; Whisper espera 16kHz y no se remuestrea aquí")
    pcm = np.frombuffer(audio_data, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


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
