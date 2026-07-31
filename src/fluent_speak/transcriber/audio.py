"""Normalización de audio a lo que espera el modelo.

Whisper quiere PCM mono a 16 kHz. Lo que llega puede ser cualquier cosa: un WAV
del navegador, un MP3 de una síntesis, o PCM crudo de un grabador que abrió el
micrófono en estéreo a 48 kHz porque es lo único que aceptaba el dispositivo.
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class RawAudio:
    """PCM crudo con su formato declarado."""

    pcm: bytes
    sample_rate: int = SAMPLE_RATE
    channels: int = 1

    @property
    def duration_s(self) -> float:
        marcos = len(self.pcm) / 2 / max(1, self.channels)
        return marcos / self.sample_rate if self.sample_rate else 0.0


def is_encoded(data: bytes) -> bool:
    """True si son bytes de un fichero de audio, no PCM suelto.

    El MP3 sin etiqueta ID3 empieza por el sincronismo de trama MPEG y hay que
    reconocerlo: tratarlo como PCM da ruido, y sobre ruido Whisper no calla,
    inventa muletillas.
    """
    if len(data) < 4:
        return False
    if data[:4] in (b"RIFF", b"OggS", b"fLaC", b"\x1aE\xdf\xa3"):  # wav, ogg, flac, webm
        return True
    if data[:3] == b"ID3":
        return True
    return data[0] == 0xFF and (data[1] & 0xE0) == 0xE0  # sincronismo MPEG


def duration_of_encoded(data: bytes) -> float:
    """Segundos de un fichero de audio, sin decodificarlo entero.

    El WAV la trae en la cabecera. Para el resto —MP3 sobre todo, que es lo que
    devuelve edge-tts— se lee de los metadatos del contenedor con av, que ya
    viene con faster-whisper. Sin esto, la velocidad de esos motores salía cero.
    """
    import io
    import wave

    if not data:
        return 0.0

    if data[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(data)) as w:
                return w.getnframes() / w.getframerate()
        except (OSError, wave.Error, ZeroDivisionError):
            return 0.0

    try:
        import av

        with av.open(io.BytesIO(data)) as contenedor:
            if contenedor.duration:
                return contenedor.duration / av.time_base
            pista = contenedor.streams.audio[0]
            if pista.duration and pista.time_base:
                return float(pista.duration * pista.time_base)
    except Exception:  # noqa: BLE001 - formato ilegible: se informa cero
        pass
    return 0.0


def to_mono_16k(audio: RawAudio) -> bytes:
    """Convierte a PCM mono de 16 kHz.

    Mezcla canales promediando y remuestrea. Con ratio entero (48k, 32k) se
    promedian grupos, que además hace de filtro; si no, interpolación lineal,
    suficiente para voz.
    """
    import numpy as np

    if not audio.pcm:
        return b""

    muestras = np.frombuffer(audio.pcm, dtype=np.int16).astype(np.float32)

    if audio.channels > 1:
        util = (len(muestras) // audio.channels) * audio.channels
        muestras = muestras[:util].reshape(-1, audio.channels).mean(axis=1)

    if audio.sample_rate != SAMPLE_RATE:
        if audio.sample_rate % SAMPLE_RATE == 0:
            factor = audio.sample_rate // SAMPLE_RATE
            util = (len(muestras) // factor) * factor
            muestras = muestras[:util].reshape(-1, factor).mean(axis=1)
        else:
            destino = int(len(muestras) * SAMPLE_RATE / audio.sample_rate)
            muestras = np.interp(
                np.linspace(0, len(muestras) - 1, destino),
                np.arange(len(muestras)),
                muestras,
            )

    return np.clip(muestras, -32768, 32767).astype(np.int16).tobytes()


def apply_gain(pcm: bytes, gain: float) -> bytes:
    """Sube o baja el volumen, recortando para no desbordar el entero."""
    if gain == 1.0 or not pcm:
        return pcm

    import numpy as np

    muestras = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * gain
    return np.clip(muestras, -32768, 32767).astype(np.int16).tobytes()


def level(pcm: bytes) -> int:
    """Nivel de 0 a 100 en escala de decibelios, como un vúmetro.

    Lineal no sirve: la voz vive entre -40 y -10 dBFS y se aplastaría contra el
    cero. Se mapea [-60, 0] dBFS a [0, 100].
    """
    import numpy as np

    if not pcm:
        return 0
    muestras = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(muestras**2)))
    if rms <= 0:
        return 0
    dbfs = 20 * np.log10(rms)
    return int(max(0.0, min(100.0, (dbfs + 60.0) / 60.0 * 100)))
