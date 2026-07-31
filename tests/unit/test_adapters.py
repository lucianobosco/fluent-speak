"""Tests de los helpers puros de los adapters (sin red ni modelos)."""

from __future__ import annotations

import io

import pytest

from fluent_speak.adapters.streamlit_components.app import _index_of
from fluent_speak.domain.model.conversation import Message
from fluent_speak.infrastructure.llm.ollama_llm import _build_ollama_prompt
from fluent_speak.infrastructure.stt.faster_whisper_stt import (
    _build_timings,
    _is_encoded_audio,
    _prepare_audio,
)
from fluent_speak.infrastructure.tts.coqui_voice import (
    CLONING_MODEL_NAME,
    DEFAULT_MODEL_NAME,
    resolve_model_name,
)
from fluent_speak.infrastructure.tts.edge_tts_voice import _estimate_duration
from fluent_speak.infrastructure.vad.webrtc_vad import WebRTCVAD
from fluent_speak.shared.audio_utils import pcm_to_wav_bytes

# ─── Ollama ──────────────────────────────────────────────────────────


def test_ollama_prompt_uses_real_newlines():
    prompt = _build_ollama_prompt([Message.system("sys"), Message.user("hola")])

    assert "\\n" not in prompt  # los saltos escapados eran un bug
    assert "[SYSTEM]\nsys" in prompt
    assert "[USER]\nhola" in prompt


def test_ollama_prompt_ends_asking_for_the_assistant_turn():
    prompt = _build_ollama_prompt([Message.user("hola")])

    assert prompt.endswith("[ASSISTANT]\n")


# ─── faster-whisper ──────────────────────────────────────────────────


def test_prepare_audio_passes_encoded_files_untouched():
    wav = pcm_to_wav_bytes(b"\x00\x01" * 100)

    prepared = _prepare_audio(wav, 16000)

    assert isinstance(prepared, io.BytesIO)
    assert prepared.getvalue() == wav


def test_mp3_without_id3_is_detected_as_encoded():
    # edge-tts devuelve MP3 crudo con sincronismo de trama, sin etiqueta ID3.
    # Sin esta detección se interpretaba como PCM y Whisper transcribía ruido.
    assert _is_encoded_audio(b"\xff\xf3d\xc4\x00")
    assert _is_encoded_audio(b"\xff\xfb\x90\x00")
    assert isinstance(_prepare_audio(b"\xff\xf3d" + b"\x00" * 100, 16000), io.BytesIO)


@pytest.mark.parametrize("header", [b"RIFF", b"OggS", b"fLaC", b"ID3\x03", b"\x1aE\xdf\xa3"])
def test_known_container_headers_are_detected(header):
    assert _is_encoded_audio(header + b"\x00" * 20)


def test_raw_pcm_is_not_mistaken_for_a_file():
    assert not _is_encoded_audio(b"\x00\x01" * 50)
    assert not _is_encoded_audio(b"")


def test_prepare_audio_converts_raw_pcm_to_normalized_floats():
    np = pytest.importorskip("numpy")
    pcm = np.array([0, 32767, -32768], dtype=np.int16).tobytes()

    prepared = _prepare_audio(pcm, 16000)

    assert prepared.dtype == np.float32
    assert prepared[0] == pytest.approx(0.0)
    assert prepared[1] == pytest.approx(1.0, abs=1e-4)
    assert prepared[2] == pytest.approx(-1.0)


def test_build_timings_extracts_segment_bounds():
    class Segment:
        def __init__(self, start, end, text):
            self.start, self.end, self.text = start, end, text

    timings = _build_timings([Segment(0.0, 1.5, " hola"), Segment(1.5, 2.0, " mundo")])

    assert timings == [
        {"start": 0.0, "end": 1.5, "text": " hola"},
        {"start": 1.5, "end": 2.0, "text": " mundo"},
    ]


def test_build_timings_skips_objects_without_bounds():
    assert _build_timings([object()]) == []


# ─── edge-tts ────────────────────────────────────────────────────────


def test_estimate_duration_is_zero_for_empty_audio():
    assert _estimate_duration(0) == 0.0


def test_estimate_duration_scales_with_size():
    assert _estimate_duration(6000) == 1.0
    assert _estimate_duration(12000) == 2.0


# ─── WebRTC VAD ──────────────────────────────────────────────────────


@pytest.mark.parametrize("sensitivity", [-1, 4, 10])
def test_vad_rejects_invalid_sensitivity(sensitivity):
    with pytest.raises(ValueError, match="sensitivity"):
        WebRTCVAD(sensitivity=sensitivity)


def test_vad_rejects_frame_sizes_webrtc_cannot_handle():
    with pytest.raises(ValueError, match="chunk_duration_ms"):
        WebRTCVAD(chunk_duration_ms=25)


def test_vad_frame_size_matches_the_configured_duration():
    vad = WebRTCVAD(sample_rate=16000, chunk_duration_ms=30)

    # 30ms a 16kHz = 480 frames = 960 bytes en 16-bit mono
    assert vad._frames_per_chunk == 480
    assert vad._bytes_per_chunk == 960


def test_vad_buffer_starts_empty_and_can_be_cleared():
    vad = WebRTCVAD()
    assert vad.captured_audio_bytes == b""
    assert not vad.is_listening

    vad._audio_buffer.append(b"abc")
    assert vad.captured_audio_bytes == b"abc"

    vad.clear_buffer()
    assert vad.captured_audio_bytes == b""


# ─── Coqui ───────────────────────────────────────────────────────────


def test_coqui_defaults_to_a_single_speaker_model():
    # XTTS exige voz de referencia: sin ella hay que ir a un modelo monolocutor
    assert resolve_model_name("", None) == DEFAULT_MODEL_NAME
    assert "xtts" not in DEFAULT_MODEL_NAME


def test_coqui_switches_to_the_cloning_model_with_a_reference():
    assert resolve_model_name("", "/audio/mi-voz.wav") == CLONING_MODEL_NAME


def test_an_explicit_model_always_wins():
    assert resolve_model_name("tts_models/es/css10/vits", "/audio/x.wav") == (
        "tts_models/es/css10/vits"
    )


# ─── Panel lateral de Streamlit ──────────────────────────────────────


def test_sidebar_index_respects_the_configured_value():
    # El desplegable de STT ignoraba la configuración y siempre marcaba "base"
    options = ["tiny", "base", "small", "medium", "large-v3"]
    assert _index_of(options, "small", fallback=1) == 2
    assert _index_of(options, "tiny", fallback=1) == 0


def test_sidebar_index_falls_back_for_unknown_values():
    assert _index_of(["a", "b"], "z", fallback=1) == 1
    assert _index_of(["a", "b"], "z") == 0


def test_input_level_grows_with_amplitude():
    from fluent_speak.infrastructure.vad.webrtc_vad import _nivel

    np = pytest.importorskip("numpy")
    silencio = np.zeros(480, dtype=np.int16).tobytes()
    flojo = (np.ones(480) * 1000).astype(np.int16).tobytes()
    fuerte = (np.ones(480) * 12000).astype(np.int16).tobytes()

    assert _nivel(silencio) == 0
    assert 0 < _nivel(flojo) < _nivel(fuerte) <= 100
    assert _nivel(b"") == 0


def test_input_level_reflects_the_gain():
    """Era el bug: el deslizador no movía el medidor porque medían micros distintos."""
    from fluent_speak.infrastructure.vad.webrtc_vad import _nivel
    from fluent_speak.shared.audio_utils import apply_gain

    np = pytest.importorskip("numpy")
    chunk = (np.ones(480) * 2000).astype(np.int16).tobytes()

    assert _nivel(apply_gain(chunk, 3.0)) > _nivel(chunk)
