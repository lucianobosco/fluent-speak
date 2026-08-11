"""Normalising audio into what the model expects.

Whisper wants mono PCM at 16 kHz. What arrives can be anything: a WAV from the
browser, an MP3 from a synthesis, or raw PCM from a recorder that opened the
microphone in stereo at 48 kHz because that was the only thing the device took.
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class RawAudio:
    """Raw PCM together with its declared format."""

    pcm: bytes
    sample_rate: int = SAMPLE_RATE
    channels: int = 1

    @property
    def duration_s(self) -> float:
        marcos = len(self.pcm) / 2 / max(1, self.channels)
        return marcos / self.sample_rate if self.sample_rate else 0.0


def is_encoded(data: bytes) -> bool:
    """True when the bytes are an audio file, not bare PCM.

    An MP3 without an ID3 tag starts with the MPEG frame sync and has to be
    recognised: treating it as PCM yields noise, and over noise Whisper does not
    stay quiet, it makes up filler words.
    """
    if len(data) < 4:
        return False
    if data[:4] in (b"RIFF", b"OggS", b"fLaC", b"\x1aE\xdf\xa3"):  # wav, ogg, flac, webm
        return True
    if data[:3] == b"ID3":
        return True
    return data[0] == 0xFF and (data[1] & 0xE0) == 0xE0  # MPEG frame sync


def duration_of_encoded(data: bytes) -> float:
    """Seconds of an audio file, without decoding the whole thing.

    WAV carries it in the header. For the rest —MP3 above all, which is what
    edge-tts returns— it is read from the container metadata with av, which
    already ships with faster-whisper. Without this, the speed of those engines
    came out as zero.
    """
    import io
    import wave

    if not data:
        return 0.0

    if data[:4] == b"RIFF":
        try:
            with wave.open(io.BytesIO(data)) as w:
                return float(w.getnframes()) / float(w.getframerate())
        except (OSError, wave.Error, ZeroDivisionError):
            return 0.0

    try:
        import av

        container = av.open(io.BytesIO(data))
        with container:
            duration = getattr(container, "duration", None)
            if duration:
                return float(duration) / av.time_base
            track = container.streams.audio[0]
            if track.duration and track.time_base:
                return float(track.duration * track.time_base)
    except Exception:  # noqa: BLE001 - unreadable format: report zero
        pass
    return 0.0


def to_mono_16k(audio: RawAudio) -> bytes:
    """Convert to mono PCM at 16 kHz.

    Channels are mixed by averaging, then the signal is resampled. With an
    integer ratio (48k, 32k) groups of samples are averaged, which doubles as a
    filter; otherwise linear interpolation, which is good enough for speech.
    """
    import numpy as np

    if not audio.pcm:
        return b""

    samples = np.frombuffer(audio.pcm, dtype=np.int16).astype(np.float32)

    if audio.channels > 1:
        util = (len(samples) // audio.channels) * audio.channels
        samples = samples[:util].reshape(-1, audio.channels).mean(axis=1)

    if audio.sample_rate != SAMPLE_RATE:
        if audio.sample_rate % SAMPLE_RATE == 0:
            factor = audio.sample_rate // SAMPLE_RATE
            util = (len(samples) // factor) * factor
            samples = samples[:util].reshape(-1, factor).mean(axis=1)
        else:
            target = int(len(samples) * SAMPLE_RATE / audio.sample_rate)
            samples = np.interp(
                np.linspace(0, len(samples) - 1, target),
                np.arange(len(samples)),
                samples,
            ).astype(np.float32)

    clipped: bytes = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
    return clipped


def apply_gain(pcm: bytes, gain: float) -> bytes:
    """Turn the volume up or down, clipping so the integer does not overflow."""
    if gain == 1.0 or not pcm:
        return pcm

    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * gain
    louder: bytes = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()
    return louder


def level(pcm: bytes) -> int:
    """Level from 0 to 100 on a decibel scale, like a VU meter.

    A linear scale is no use: speech lives between -40 and -10 dBFS and would be
    squashed against zero. [-60, 0] dBFS is mapped to [0, 100].
    """
    import numpy as np

    if not pcm:
        return 0
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(samples**2)))
    if rms <= 0:
        return 0
    dbfs = 20 * np.log10(rms)
    return int(max(0.0, min(100.0, (dbfs + 60.0) / 60.0 * 100)))
