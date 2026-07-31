"""Coqui-TTS TTS adapter - Implements the TextToSpeechProvider port using Coqui TTS engine."""

from __future__ import annotations

import os
from typing import Any

from loguru import logger

from fluent_speak.domain.port.tts_port import SynthesisResult, TextToSpeechProvider
from fluent_speak.shared.audio_utils import pcm_to_wav_bytes

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Monolocutor español: sintetiza sin voz de referencia, es el caso por defecto
DEFAULT_MODEL_NAME = "tts_models/es/mai/tacotron2-DDC"

# Dónde buscar los WAV de referencia si no hay ninguno configurado
DIRECTORIO_VOCES = os.getenv("FLUENT_SPEAK_VOICES", "/models/voces")

# Multilingüe con clonación. XTTS *exige* una referencia, así que solo se elige
# cuando hay speaker_wav: ponerlo por defecto rompía la síntesis sin referencia.
CLONING_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"


def resolve_model_name(model_name: str, speaker_wav: str | None) -> str:
    """Elige el modelo de Coqui según haya o no voz de referencia."""
    if model_name:
        return model_name
    return CLONING_MODEL_NAME if speaker_wav else DEFAULT_MODEL_NAME


class CoquiTTSConfig:
    """Configuration for the Coqui-TTS adapter.

    Attributes:
        model_name: TTS model identifier (e.g. "tts_models/es/mai/tacotron2-DDC" o ruta local).
        config_path: Path to model config file (optional, auto-detected if None).
        speaker_wav: Reference audio for voice cloning (optional).
        language: Target language code (e.g. "es", "en").
        device: "auto", "cuda" o "cpu". En CPU, XTTS tarda segundos por frase.
        speed: Velocidad por defecto, si el modelo la soporta de forma nativa.
    """

    def __init__(
        self,
        model_name: str = "",
        config_path: str | None = None,
        speaker_wav: str | None = None,
        language: str = "es",
        device: str = "auto",
        speed: float = 1.0,
    ) -> None:
        self.model_name = model_name
        self.config_path = config_path
        self.speaker_wav = speaker_wav
        self.language = language
        self.device = device
        self.speed = speed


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

        # El modelo se elige según haya referencia, así que hay que resolverla antes
        speaker_wav = voice or self._config.speaker_wav
        model = self._get_model(speaker_wav)

        # Run synthesis in executor (TTS is CPU-bound)
        def _synthesize() -> tuple[Any, int]:
            """Execute TTS synthesis synchronously."""
            import numpy as np

            tts_kwargs: dict[str, Any] = dict(kwargs)
            tts_kwargs.pop("sample_rate", None)
            if speaker_wav:
                tts_kwargs["speaker_wav"] = speaker_wav
            if getattr(model, "is_multi_lingual", False):
                tts_kwargs.setdefault("language", self._config.language)

            # XTTS acelera de forma nativa, sin tocar el tono. Remuestrear, que es
            # lo que hace _adjust_speed, deja voz de ardilla.
            velocidad = speed if speed != 1.0 else self._config.speed
            nativa = velocidad != 1.0 and _acepta_speed(model)
            if nativa:
                tts_kwargs["speed"] = velocidad

            # TTS.api.TTS.tts() devuelve la forma de onda como lista de floats
            audio_array = np.asarray(model.tts(text=text, **tts_kwargs), dtype=np.float32)

            # El sample rate real lo publica el synthesizer del modelo
            sample_rate = kwargs.get(
                "sample_rate",
                getattr(getattr(model, "synthesizer", None), "output_sample_rate", 22050),
            )

            # Solo si el modelo no supo hacerlo él mismo
            if velocidad != 1.0 and not nativa:
                audio_array = _adjust_speed(audio_array, velocidad)

            return audio_array, int(sample_rate)

        loop = asyncio.get_running_loop()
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
        """WAV de referencia disponibles para clonar.

        En Coqui la "voz" no es un nombre de catálogo sino un fichero, así que
        se listan los .wav de la carpeta de voces.
        """
        from pathlib import Path

        carpetas = []
        if self._config.speaker_wav:
            carpetas.append(Path(self._config.speaker_wav).parent)
        carpetas.append(Path(DIRECTORIO_VOCES))

        encontrados: list[str] = []
        for carpeta in carpetas:
            if carpeta.is_dir():
                encontrados.extend(str(w) for w in sorted(carpeta.glob("*.wav")))
        # Sin duplicados y conservando el orden
        return list(dict.fromkeys(encontrados))

    # -- internal helpers ----------------------------------------------------

    def _get_model(self, speaker_wav: str | None = None) -> Any:
        """Lazy-initialize the Coqui TTS model.

        Args:
            speaker_wav: Voz de referencia; decide si hace falta un modelo con
                clonación. Solo cuenta en la primera llamada: el modelo se cachea.
        """
        if self._model is None:
            try:
                from TTS.api import TTS  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError(
                    "coqui-tts package is required for TTS adapter. "
                    "Install it with: pip install coqui-tts"
                ) from exc

            model_kwargs: dict[str, Any] = {
                "model_name": resolve_model_name(
                    self._config.model_name, speaker_wav or self._config.speaker_wav
                ),
                "progress_bar": False,
            }
            if self._config.config_path:
                model_kwargs["config_path"] = self._config.config_path

            modelo = TTS(**model_kwargs)

            # Sin esto XTTS corre en CPU y tarda segundos por frase
            destino = self._config.device
            if destino == "auto":
                import torch  # type: ignore[import-untyped]

                destino = "cuda" if torch.cuda.is_available() else "cpu"
            if destino != "cpu":
                modelo = modelo.to(destino)
            logger.info(f"Coqui TTS en {destino}: {model_kwargs['model_name']}")

            self._model = modelo
        return self._model


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _adjust_speed(audio: Any, speed: float) -> Any:  # type: ignore[unused-ignore]
    """Adjust audio speed using time-stretching (simple resampling approach)."""
    import numpy as np

    if speed <= 0:
        speed = 0.01
    audio = np.asarray(audio)
    # Simple approach: resample by adjusting indices
    num_samples = int(len(audio) / speed)
    indices = np.linspace(0, len(audio) - 1, num_samples)
    return np.interp(indices, np.arange(len(audio)), audio).astype(audio.dtype)


def _numpy_to_wav(audio: Any, sample_rate: int) -> bytes:  # type: ignore[unused-ignore]
    """Convert a float32/int16 numpy waveform to a valid mono WAV file."""
    import numpy as np

    audio = np.asarray(audio)

    # Normalize to 16-bit PCM
    if audio.dtype != np.int16:
        audio = np.clip(audio, -1.0, 1.0)
        audio = (audio * 32767).astype(np.int16)

    return pcm_to_wav_bytes(audio.tobytes(), sample_rate=sample_rate, num_channels=1)


def _acepta_speed(model: Any) -> bool:
    """True si el `tts()` del modelo admite el argumento `speed`."""
    import inspect

    try:
        return "speed" in inspect.signature(model.tts).parameters
    except (TypeError, ValueError):  # pragma: no cover - firma no inspeccionable
        return False
