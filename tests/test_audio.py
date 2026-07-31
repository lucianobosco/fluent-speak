"""Tests de la normalización de audio. Sin modelo ni hardware."""

from __future__ import annotations

import numpy as np
import pytest

from fluent_speak.transcriber.audio import RawAudio, apply_gain, is_encoded, level, to_mono_16k


def pcm(valores: list[int]) -> bytes:
    return np.array(valores, dtype=np.int16).tobytes()


# ─── Detección de formato ────────────────────────────────────────────


@pytest.mark.parametrize("cabecera", [b"RIFF", b"OggS", b"fLaC", b"ID3\x04", b"\x1aE\xdf\xa3"])
def test_known_containers_are_detected(cabecera):
    assert is_encoded(cabecera + b"\x00" * 20)


def test_mp3_without_id3_is_detected():
    """edge-tts devuelve MP3 crudo: tratarlo como PCM da ruido, y sobre ruido
    Whisper inventa muletillas en vez de callarse."""
    assert is_encoded(b"\xff\xf3d\xc4" + b"\x00" * 20)
    assert is_encoded(b"\xff\xfb\x90\x00" + b"\x00" * 20)


def test_raw_pcm_is_not_mistaken_for_a_file():
    assert not is_encoded(pcm([0, 1, 2, 3] * 10))
    assert not is_encoded(b"")


# ─── Conversión a mono 16 kHz ────────────────────────────────────────


def test_stereo_48k_becomes_mono_16k():
    # 30 ms a 48 kHz estéreo = 1440 marcos = 2880 muestras -> 480 muestras
    entrada = RawAudio(np.tile([1000, 2000], 1440).astype(np.int16).tobytes(), 48000, 2)

    assert len(to_mono_16k(entrada)) == 960  # 480 muestras de 16 bits


def test_channels_are_averaged_not_dropped():
    entrada = RawAudio(pcm([1000, 3000]), 16000, 2)

    assert np.frombuffer(to_mono_16k(entrada), dtype=np.int16)[0] == 2000


def test_non_integer_ratio_resamples_by_interpolation():
    entrada = RawAudio(np.zeros(1323, dtype=np.int16).tobytes(), 44100, 1)

    assert len(to_mono_16k(entrada)) == 960


def test_already_normalized_audio_is_untouched():
    entrada = RawAudio(pcm([5, -5] * 240))

    assert to_mono_16k(entrada) == entrada.pcm


def test_empty_audio_survives():
    assert to_mono_16k(RawAudio(b"")) == b""


def test_duration_accounts_for_channels():
    assert RawAudio(pcm([0] * 32000), 16000, 1).duration_s == pytest.approx(2.0)
    assert RawAudio(pcm([0] * 32000), 16000, 2).duration_s == pytest.approx(1.0)


# ─── Ganancia y nivel ────────────────────────────────────────────────


def test_gain_multiplies_and_clips():
    assert list(np.frombuffer(apply_gain(pcm([100, -100]), 2.0), dtype=np.int16)) == [200, -200]
    # Sin recorte, 20000*4 desborda el entero y suena a ruido
    assert list(np.frombuffer(apply_gain(pcm([20000, -20000]), 4.0), dtype=np.int16)) == [
        32767,
        -32768,
    ]


def test_gain_of_one_is_a_noop():
    original = pcm([1, 2, 3])
    assert apply_gain(original, 1.0) is original


def test_level_grows_with_amplitude():
    silencio = pcm([0] * 480)
    flojo = pcm([500] * 480)
    fuerte = pcm([12000] * 480)

    assert level(silencio) == 0
    assert 0 < level(flojo) < level(fuerte) <= 100


def test_level_is_logarithmic_not_linear():
    """En escala lineal la voz normal se aplastaría contra el cero."""
    bajo = level(pcm([300] * 480))
    alto = level(pcm([3000] * 480))

    # Diez veces más amplitud son +20 dB, un tercio de la barra, no diez veces
    assert 25 < alto - bajo < 40


# ─── Duración de ficheros codificados ────────────────────────────────


def test_wav_duration_comes_from_the_header():
    """Sin esto el diagnóstico informaba 0 s de audio y la velocidad salía mal."""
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


def test_other_formats_report_zero_instead_of_guessing():
    from fluent_speak.transcriber.audio import duration_of_encoded

    assert duration_of_encoded(b"\xff\xf3d\xc4" + b"\x00" * 100) == 0.0
    assert duration_of_encoded(b"") == 0.0


def test_mp3_duration_is_read_from_the_container():
    """edge-tts devuelve MP3: sin esto la velocidad de ese motor salía cero."""
    import io
    import wave

    import av

    from fluent_speak.transcriber.audio import duration_of_encoded

    # Generar un MP3 de 1 s con av, que ya viene con faster-whisper
    crudo = io.BytesIO()
    with wave.open(crudo, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(16000, dtype=np.int16).tobytes())
    crudo.seek(0)

    salida = io.BytesIO()
    with av.open(crudo) as entrada, av.open(salida, "w", format="mp3") as destino:
        pista = destino.add_stream("mp3", rate=16000)
        for marco in entrada.decode(audio=0):
            marco.pts = None
            for paquete in pista.encode(marco):
                destino.mux(paquete)
        for paquete in pista.encode(None):
            destino.mux(paquete)

    assert duration_of_encoded(salida.getvalue()) == pytest.approx(1.0, abs=0.1)
