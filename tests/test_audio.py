"""Audio normalization tests. No model, no hardware."""

from __future__ import annotations

import numpy as np
import pytest

from fluent_speak.transcriber.audio import RawAudio, apply_gain, is_encoded, level, to_mono_16k


def pcm(valores: list[int]) -> bytes:
    return np.array(valores, dtype=np.int16).tobytes()


# ─── Format detection ────────────────────────────────────────────────


@pytest.mark.parametrize("cabecera", [b"RIFF", b"OggS", b"fLaC", b"ID3\x04", b"\x1aE\xdf\xa3"])
def test_known_containers_are_detected(cabecera) -> None:
    assert is_encoded(cabecera + b"\x00" * 20)


def test_mp3_without_id3_is_detected() -> None:
    """edge-tts returns raw MP3: treating it as PCM produces noise, and on noise
    Whisper makes up filler words instead of staying quiet."""
    assert is_encoded(b"\xff\xf3d\xc4" + b"\x00" * 20)
    assert is_encoded(b"\xff\xfb\x90\x00" + b"\x00" * 20)


def test_raw_pcm_is_not_mistaken_for_a_file() -> None:
    assert not is_encoded(pcm([0, 1, 2, 3] * 10))
    assert not is_encoded(b"")


# ─── Conversion to mono 16 kHz ───────────────────────────────────────


def test_stereo_48k_becomes_mono_16k() -> None:
    # 30 ms at 48 kHz stereo = 1440 frames = 2880 samples -> 480 samples
    entry = RawAudio(np.tile([1000, 2000], 1440).astype(np.int16).tobytes(), 48000, 2)

    assert len(to_mono_16k(entry)) == 960  # 480 samples of 16 bits


def test_channels_are_averaged_not_dropped() -> None:
    entry = RawAudio(pcm([1000, 3000]), 16000, 2)

    assert np.frombuffer(to_mono_16k(entry), dtype=np.int16)[0] == 2000


def test_non_integer_ratio_resamples_by_interpolation() -> None:
    entry = RawAudio(np.zeros(1323, dtype=np.int16).tobytes(), 44100, 1)

    assert len(to_mono_16k(entry)) == 960


def test_already_normalized_audio_is_untouched() -> None:
    entry = RawAudio(pcm([5, -5] * 240))

    assert to_mono_16k(entry) == entry.pcm


def test_empty_audio_survives() -> None:
    assert to_mono_16k(RawAudio(b"")) == b""


def test_duration_accounts_for_channels() -> None:
    assert RawAudio(pcm([0] * 32000), 16000, 1).duration_s == pytest.approx(2.0)
    assert RawAudio(pcm([0] * 32000), 16000, 2).duration_s == pytest.approx(1.0)


# ─── Gain and level ──────────────────────────────────────────────────


def test_gain_multiplies_and_clips() -> None:
    assert list(np.frombuffer(apply_gain(pcm([100, -100]), 2.0), dtype=np.int16)) == [200, -200]
    # Without clipping, 20000*4 overflows the integer and turns into noise
    assert list(np.frombuffer(apply_gain(pcm([20000, -20000]), 4.0), dtype=np.int16)) == [
        32767,
        -32768,
    ]


def test_gain_of_one_is_a_noop() -> None:
    original = pcm([1, 2, 3])
    assert apply_gain(original, 1.0) is original


def test_level_grows_with_amplitude() -> None:
    silencio = pcm([0] * 480)
    flojo = pcm([500] * 480)
    fuerte = pcm([12000] * 480)

    assert level(silencio) == 0
    assert 0 < level(flojo) < level(fuerte) <= 100


def test_level_is_logarithmic_not_linear() -> None:
    """On a linear scale ordinary speech would be squashed against zero."""
    bajo = level(pcm([300] * 480))
    alto = level(pcm([3000] * 480))

    # Ten times the amplitude is +20 dB, a nudge on the bar, not ten times as much
    assert 25 < alto - bajo < 40


# ─── Duration of encoded files ───────────────────────────────────────


def test_wav_duration_comes_from_the_header() -> None:
    """Without this the diagnostics reported 0 s of audio and the speed ratio came out wrong."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(24000, dtype=np.int16).tobytes())

    from fluent_speak.transcriber.audio import duration_of_encoded

    assert duration_of_encoded(buf.getvalue()) == pytest.approx(1.5)


def test_other_formats_report_zero_instead_of_guessing() -> None:
    from fluent_speak.transcriber.audio import duration_of_encoded

    assert duration_of_encoded(b"\xff\xf3d\xc4" + b"\x00" * 100) == 0.0
    assert duration_of_encoded(b"") == 0.0


def test_mp3_duration_is_read_from_the_container() -> None:
    """edge-tts returns MP3: without this, that engine's speed ratio came out as zero."""
    import io
    import wave

    import av

    from fluent_speak.transcriber.audio import duration_of_encoded

    # Build a 1 s MP3 with av, which already ships with faster-whisper
    raw = io.BytesIO()
    with wave.open(raw, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
    raw.seek(0)

    out = io.BytesIO()
    with av.open(raw) as entry, av.open(out, "w", format="mp3") as target:
        track = target.add_stream("mp3", rate=16000)
        for marco in entry.decode(audio=0):
            marco.pts = None
            for paquete in track.encode(marco):
                target.mux(paquete)
        for paquete in track.encode(None):
            target.mux(paquete)

    assert duration_of_encoded(out.getvalue()) == pytest.approx(1.0, abs=0.1)
