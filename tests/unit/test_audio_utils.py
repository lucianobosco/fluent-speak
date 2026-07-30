"""Tests de las utilidades de audio."""

from __future__ import annotations

import io
import wave

from fluent_speak.shared.audio_utils import pcm_to_wav_bytes, split_audio_chunks

PCM = b"\x00\x01" * 800  # 800 samples de 16 bits


def test_pcm_to_wav_produces_a_readable_wav():
    data = pcm_to_wav_bytes(PCM, sample_rate=16000, num_channels=1)

    with wave.open(io.BytesIO(data)) as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16000
        assert wav.readframes(wav.getnframes()) == PCM


def test_pcm_to_wav_honours_channels_and_rate():
    data = pcm_to_wav_bytes(PCM, sample_rate=24000, num_channels=2)

    with wave.open(io.BytesIO(data)) as wav:
        assert wav.getnchannels() == 2
        assert wav.getframerate() == 24000


def test_pcm_to_wav_on_empty_input_is_still_valid():
    with wave.open(io.BytesIO(pcm_to_wav_bytes(b""))) as wav:
        assert wav.getnframes() == 0


def test_split_audio_chunks_covers_all_the_input():
    chunks = list(split_audio_chunks(PCM, chunk_size_samples=500))

    assert b"".join(chunks) == PCM
    assert all(len(c) <= 500 for c in chunks)
    assert len(chunks) == 4  # 1600 bytes / 500
