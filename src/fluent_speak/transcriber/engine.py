"""Motor de transcripción sobre faster-whisper.

Aislado detrás de un protocolo para poder cambiarlo o doblarlo en los tests sin
tocar el resto del módulo.
"""

from __future__ import annotations

from typing import Any, Protocol

from fluent_speak.transcriber.config import TranscriberConfig
from fluent_speak.transcriber.models import Segment


class Engine(Protocol):
    """Lo mínimo que tiene que saber hacer un motor de transcripción."""

    def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Segment], str | None]:
        """Transcribe audio ya normalizado.

        Args:
            pcm: float32 en [-1, 1] a 16 kHz.
            language: Idioma forzado, o None para detectarlo.

        Returns:
            Los segmentos y el idioma detectado.
        """
        ...


class FasterWhisperEngine(Engine):
    """faster-whisper, que usa CTranslate2 y corre en CPU o GPU.

    El modelo se carga en la primera transcripción, no al construir: así el
    objeto se puede crear en cualquier sitio sin pagar segundos ni memoria.
    """

    def __init__(self, config: TranscriberConfig | None = None) -> None:
        self._config = config or TranscriberConfig()
        self._model: Any = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Carga el modelo. Útil para pagar el coste cuando uno quiere."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper es necesario para transcribir. "
                'Instalalo con: pip install -e ".[stt]"'
            ) from exc

        self._model = WhisperModel(
            self._config.model,
            device=self._config.device,
            compute_type=self._config.compute_type,
        )

    def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Segment], str | None]:
        self.load()

        opciones: dict[str, Any] = {
            "language": language,
            "beam_size": self._config.beam_size,
            # Las tres defensas contra las alucinaciones sobre ruido. Whisper
            # sobre silencio no devuelve vacío: suelta muletillas aprendidas.
            "vad_filter": self._config.vad_filter,
            "condition_on_previous_text": self._config.condition_on_previous_text,
            "no_speech_threshold": self._config.no_speech_threshold,
        }
        if self._config.initial_prompt:
            opciones["initial_prompt"] = self._config.initial_prompt

        segmentos, info = self._model.transcribe(pcm, **opciones)

        # `segmentos` es perezoso: consumirlo es lo que dispara la inferencia
        resultado = [
            Segment(
                start=float(s.start),
                end=float(s.end),
                text=s.text,
                no_speech_prob=float(getattr(s, "no_speech_prob", 0.0)),
            )
            for s in segmentos
        ]
        return resultado, getattr(info, "language", None)
