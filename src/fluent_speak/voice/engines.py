"""Synthesis engines, each one behind the same protocol.

The three have very different natures and it is worth keeping that in mind:

- Piper runs locally on ONNX, on CPU and in milliseconds.
- edge-tts goes over the network to Microsoft's servers, so there is a
  round-trip latency, but it delivers the audio in chunks and playback can start
  earlier.
- XTTS clones a voice from a reference WAV, with high quality in exchange for
  seconds and VRAM.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from fluent_speak.voice.config import VoiceConfig
from fluent_speak.voice.models import Speech


class Engine(Protocol):
    """The minimum a voice engine has to know how to do."""

    name: str

    def synthesize(self, text: str) -> Speech:
        """Turn text into audio."""
        ...

    def load(self) -> None:
        """Get the engine ready. Kept separate so the cost can be paid whenever we want."""
        ...


class PiperEngine(Engine):
    """Piper: ONNX locally, no network and no GPU.

    A voice is a pair of files, the .onnx and its .json next to it.
    """

    name = "piper"

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig(engine="piper")
        self._loaded: Any = None

    def load(self) -> None:
        if self._loaded is not None:
            return
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise RuntimeError(
                'Piper is needed for this engine. Install it with: pip install -e ".[piper]"'
            ) from exc

        model = Path(self._config.voice)
        if not model.is_file():
            raise RuntimeError(f"No Piper voice at {model}")
        self._loaded = PiperVoice.load(str(model))

    def synthesize(self, text: str) -> Speech:
        import io
        import wave

        started = time.monotonic()
        self.load()

        from piper import SynthesisConfig

        # length_scale is the inverse of speed: it stretches or shrinks each sound
        settings = SynthesisConfig(
            speaker_id=self._config.speaker or None,
            length_scale=1.0 / self._config.speed if self._config.speed else 1.0,
            noise_scale=self._config.variation,
            noise_w_scale=self._config.cadence,
            volume=1.0 + self._config.volume_pct / 100,
        )

        # Piper writes WAV directly; it does not yield in chunks, so the time to
        # first audio and the total time are the same
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as out:
            self._loaded.synthesize_wav(text, out, syn_config=settings)

        elapsed = time.monotonic() - started
        return Speech(
            audio=buffer.getvalue(),
            format="wav",
            sample_rate=self._loaded.config.sample_rate,
            first_chunk_s=elapsed,
            elapsed_s=elapsed,
        )


class EdgeEngine(Engine):
    """edge-tts: Microsoft's neural voices, over the network.

    It delivers the audio in chunks, so the first chunk arrives well before the
    last one. It returns MP3, not WAV.
    """

    name = "edge"

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig(engine="edge", voice="es-AR-TomasNeural")

    def load(self) -> None:
        """Nothing to load: the model lives on the other side of the network."""

    def synthesize(self, text: str) -> Speech:
        import asyncio

        return asyncio.run(self._synthesize(text))

    async def _synthesize(self, text: str) -> Speech:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                'edge-tts is needed for this engine. Install it with: pip install -e ".[edge]"'
            ) from exc

        started = time.monotonic()
        # edge-tts wants the tweaks as relative offsets, not absolute values
        communicate = edge_tts.Communicate(
            text,
            self._config.voice,
            rate=f"{int(self._config.speed * 100) - 100:+d}%",
            volume=f"{self._config.volume_pct:+d}%",
            pitch=f"{self._config.pitch_hz:+d}Hz",
        )

        chunks: list[bytes] = []
        first = 0.0
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                if not chunks:
                    first = time.monotonic() - started
                chunks.append(chunk["data"])

        return Speech(
            audio=b"".join(chunks),
            format="mp3",
            sample_rate=24000,
            first_chunk_s=first,
            elapsed_s=time.monotonic() - started,
        )


class XttsEngine(Engine):
    """Coqui XTTS: clones a voice from a reference WAV.

    The best-sounding one and the most expensive: seconds per phrase, and a GPU
    to make that bearable.
    """

    name = "xtts"
    MODEL = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig(engine="xtts")
        self._tts: Any = None

    def load(self) -> None:
        if self._tts is not None:
            return
        try:
            from TTS.api import TTS
        except ImportError as exc:
            raise RuntimeError(
                'Coqui is needed for this engine. Install it with: pip install -e ".[xtts]"'
            ) from exc

        model = TTS(model_name=self.MODEL, progress_bar=False)

        target = self._config.device
        if target == "auto":
            import torch

            target = "cuda" if torch.cuda.is_available() else "cpu"
        if target != "cpu":
            model = model.to(target)
        self._tts = model

    def synthesize(self, text: str) -> Speech:
        import numpy as np

        from fluent_speak.voice.wav import pcm_to_wav

        started = time.monotonic()
        self.load()

        reference = self._config.voice
        if not reference or not Path(reference).is_file():
            raise RuntimeError(f"XTTS needs a reference WAV; {reference} is missing")

        waveform = self._tts.tts(
            text=text,
            speaker_wav=reference,
            language=self._config.language,
            speed=self._config.speed,
        )
        samples = np.clip(np.asarray(waveform, dtype=np.float32), -1.0, 1.0)
        pcm = (samples * 32767).astype(np.int16).tobytes()
        sample_rate = getattr(getattr(self._tts, "synthesizer", None), "output_sample_rate", 24000)

        elapsed = time.monotonic() - started
        return Speech(
            audio=pcm_to_wav(pcm, sample_rate),
            format="wav",
            sample_rate=sample_rate,
            # It does not yield in chunks: until it finishes there is nothing to hear
            first_chunk_s=elapsed,
            elapsed_s=elapsed,
        )


ENGINES: dict[str, Callable[[VoiceConfig], Engine]] = {
    "piper": PiperEngine,
    "edge": EdgeEngine,
    "xtts": XttsEngine,
}


def build(config: VoiceConfig) -> Engine:
    """Create the engine named by the configuration."""
    cls_ = ENGINES.get(config.engine)
    if cls_ is None:
        raise ValueError(f"Unknown voice engine: {config.engine!r}. There is: {list(ENGINES)}")
    engine: Engine = cls_(config)
    return engine
