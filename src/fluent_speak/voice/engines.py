"""Motores de síntesis, cada uno detrás del mismo protocolo.

Los tres tienen naturalezas muy distintas y conviene tenerlo presente:

- Piper corre en local sobre ONNX, en CPU y en milisegundos.
- edge-tts va por red a los servidores de Microsoft, así que hay latencia de ida
  y vuelta, pero entrega el audio en trozos y se puede empezar a reproducir antes.
- XTTS clona una voz a partir de un WAV de referencia, con calidad alta y a
  cambio de segundos y de VRAM.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from fluent_speak.voice.config import VoiceConfig
from fluent_speak.voice.models import Speech


class Engine(Protocol):
    """Lo mínimo que tiene que saber hacer un motor de voz."""

    name: str

    def synthesize(self, text: str) -> Speech:
        """Convierte texto en audio."""
        ...

    def load(self) -> None:
        """Deja el motor listo. Separado para poder pagar el coste cuando uno quiera."""
        ...


class PiperEngine(Engine):
    """Piper: ONNX en local, sin red y sin GPU.

    La voz es un par de ficheros, el .onnx y su .json al lado.
    """

    name = "piper"

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig(engine="piper")
        self._voz: Any = None

    def load(self) -> None:
        if self._voz is not None:
            return
        try:
            from piper import PiperVoice
        except ImportError as exc:
            raise RuntimeError(
                'Piper es necesario para este motor. Instalalo con: pip install -e ".[piper]"'
            ) from exc

        modelo = Path(self._config.voice)
        if not modelo.is_file():
            raise RuntimeError(f"No está la voz de Piper en {modelo}")
        self._voz = PiperVoice.load(str(modelo))

    def synthesize(self, text: str) -> Speech:
        import io
        import wave

        inicio = time.monotonic()
        self.load()

        from piper import SynthesisConfig

        # length_scale es lo inverso de la velocidad: estira o encoge cada sonido
        ajustes = SynthesisConfig(
            speaker_id=self._config.speaker or None,
            length_scale=1.0 / self._config.speed if self._config.speed else 1.0,
            noise_scale=self._config.variation,
            noise_w_scale=self._config.cadence,
            volume=1.0 + self._config.volume_pct / 100,
        )

        # Piper escribe WAV directamente; no entrega en trozos, así que el
        # primer audio y el total coinciden
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as salida:
            self._voz.synthesize_wav(text, salida, syn_config=ajustes)

        transcurrido = time.monotonic() - inicio
        return Speech(
            audio=buffer.getvalue(),
            format="wav",
            sample_rate=self._voz.config.sample_rate,
            first_chunk_s=transcurrido,
            elapsed_s=transcurrido,
        )


class EdgeEngine(Engine):
    """edge-tts: las voces neuronales de Microsoft, por red.

    Entrega el audio en trozos, así que el primer trozo llega bastante antes que
    el último. Devuelve MP3, no WAV.
    """

    name = "edge"

    def __init__(self, config: VoiceConfig | None = None) -> None:
        self._config = config or VoiceConfig(engine="edge", voice="es-AR-TomasNeural")

    def load(self) -> None:
        """No hay nada que cargar: el modelo está del otro lado de la red."""

    def synthesize(self, text: str) -> Speech:
        import asyncio

        return asyncio.run(self._sintetizar(text))

    async def _sintetizar(self, text: str) -> Speech:
        try:
            import edge_tts
        except ImportError as exc:
            raise RuntimeError(
                'edge-tts es necesario para este motor. Instalalo con: pip install -e ".[edge]"'
            ) from exc

        inicio = time.monotonic()
        # edge-tts quiere los ajustes como desvíos relativos, no absolutos
        communicate = edge_tts.Communicate(
            text,
            self._config.voice,
            rate=f"{int(self._config.speed * 100) - 100:+d}%",
            volume=f"{self._config.volume_pct:+d}%",
            pitch=f"{self._config.pitch_hz:+d}Hz",
        )

        trozos: list[bytes] = []
        primero = 0.0
        async for trozo in communicate.stream():
            if trozo.get("type") == "audio" and trozo.get("data"):
                if not trozos:
                    primero = time.monotonic() - inicio
                trozos.append(trozo["data"])

        return Speech(
            audio=b"".join(trozos),
            format="mp3",
            sample_rate=24000,
            first_chunk_s=primero,
            elapsed_s=time.monotonic() - inicio,
        )


class XttsEngine(Engine):
    """Coqui XTTS: clona una voz a partir de un WAV de referencia.

    El de más calidad y el más caro: segundos por frase y GPU para que sea
    soportable.
    """

    name = "xtts"
    MODELO = "tts_models/multilingual/multi-dataset/xtts_v2"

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
                'Coqui es necesario para este motor. Instalalo con: pip install -e ".[xtts]"'
            ) from exc

        modelo = TTS(model_name=self.MODELO, progress_bar=False)

        destino = self._config.device
        if destino == "auto":
            import torch

            destino = "cuda" if torch.cuda.is_available() else "cpu"
        if destino != "cpu":
            modelo = modelo.to(destino)
        self._tts = modelo

    def synthesize(self, text: str) -> Speech:
        import numpy as np

        from fluent_speak.voice.wav import pcm_to_wav

        inicio = time.monotonic()
        self.load()

        referencia = self._config.voice
        if not referencia or not Path(referencia).is_file():
            raise RuntimeError(f"XTTS necesita un WAV de referencia; no está {referencia}")

        onda = self._tts.tts(
            text=text,
            speaker_wav=referencia,
            language=self._config.language,
            speed=self._config.speed,
        )
        muestras = np.clip(np.asarray(onda, dtype=np.float32), -1.0, 1.0)
        pcm = (muestras * 32767).astype(np.int16).tobytes()
        frecuencia = getattr(getattr(self._tts, "synthesizer", None), "output_sample_rate", 24000)

        transcurrido = time.monotonic() - inicio
        return Speech(
            audio=pcm_to_wav(pcm, frecuencia),
            format="wav",
            sample_rate=frecuencia,
            # No entrega en trozos: hasta que no termina no hay nada que oír
            first_chunk_s=transcurrido,
            elapsed_s=transcurrido,
        )


MOTORES: dict[str, type[Engine]] = {
    "piper": PiperEngine,
    "edge": EdgeEngine,
    "xtts": XttsEngine,
}


def build(config: VoiceConfig) -> Engine:
    """Crea el motor que diga la configuración."""
    clase = MOTORES.get(config.engine)
    if clase is None:
        raise ValueError(f"Motor de voz desconocido: {config.engine!r}. Hay: {list(MOTORES)}")
    return clase(config)
