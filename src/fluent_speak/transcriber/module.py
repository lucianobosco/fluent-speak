"""La caja 2: recibe audio, devuelve texto.

Sin hardware y sin estado de conversación. Lo único que guarda son contadores de
diagnóstico, que no cambian lo que devuelve.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from fluent_speak.transcriber.audio import (
    RawAudio,
    duration_of_encoded,
    is_encoded,
    to_mono_16k,
)
from fluent_speak.transcriber.config import TranscriberConfig
from fluent_speak.transcriber.diagnostics import Attempt, Diagnostics
from fluent_speak.transcriber.engine import Engine, FasterWhisperEngine
from fluent_speak.transcriber.models import Transcription

SAMPLE_RATE = 16000


class Transcriber:
    """Audio a texto.

    Acepta tanto ficheros ya codificados (WAV, MP3, Ogg…) como PCM crudo, porque
    quien graba no siempre puede entregar 16 kHz mono: casi ningún dispositivo
    ALSA abre así.

    Uso:
        t = Transcriber()
        r = await t.transcribe(open("frase.wav", "rb").read())
        print(r.text)
    """

    def __init__(
        self,
        config: TranscriberConfig | None = None,
        engine: Engine | None = None,
    ) -> None:
        self.config = config or TranscriberConfig()
        self._engine = engine or FasterWhisperEngine(self.config)
        self.diagnostics = Diagnostics()

    async def transcribe(
        self,
        audio: bytes | RawAudio,
        language: str | None = None,
    ) -> Transcription:
        """Transcribe un audio completo.

        Args:
            audio: Bytes de un fichero de audio, o RawAudio si es PCM crudo y hay
                que decir en qué formato viene.
            language: Idioma forzado para esta llamada. None usa el de la config.

        Returns:
            La transcripción, vacía si no se reconoció nada.
        """
        idioma = language if language is not None else self.config.language
        inicio = time.monotonic()

        try:
            entrada, duracion = self._preparar(audio)
            segmentos, detectado = await asyncio.to_thread(self._engine.transcribe, entrada, idioma)
        except Exception as exc:
            self.diagnostics.record(Attempt(0.0, time.monotonic() - inicio, "", error=str(exc)))
            raise

        transcurrido = time.monotonic() - inicio
        texto = "".join(s.text for s in segmentos).strip()

        self.diagnostics.record(
            Attempt(duracion, transcurrido, texto, language=detectado or idioma)
        )
        return Transcription(
            text=texto,
            segments=segmentos,
            language=detectado or idioma,
            audio_duration_s=duracion,
            elapsed_s=transcurrido,
        )

    def warm_up(self) -> None:
        """Carga el modelo ahora, para que la primera transcripción no lo pague."""
        if isinstance(self._engine, FasterWhisperEngine):
            self._engine.load()

    # -- interno --------------------------------------------------------------

    def _preparar(self, audio: bytes | RawAudio) -> tuple[Any, float]:
        """Deja el audio como lo quiere el motor y calcula cuánto dura.

        Los ficheros codificados se pasan tal cual: faster-whisper los decodifica
        con ffmpeg y evita una conversión de más.
        """
        import io

        import numpy as np

        if isinstance(audio, bytes):
            if is_encoded(audio):
                # Se pasa tal cual: faster-whisper lo decodifica con ffmpeg y
                # se evita una conversión de más
                return io.BytesIO(audio), duration_of_encoded(audio)
            audio = RawAudio(audio)

        pcm = to_mono_16k(audio)
        muestras = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        return muestras, len(muestras) / SAMPLE_RATE
