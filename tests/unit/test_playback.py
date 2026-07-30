"""Tests de la selección de reproductor de audio."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from fluent_speak.infrastructure.audio.playback import play_audio, select_player


def _which(*available: str):
    """Simula shutil.which con un conjunto fijo de binarios instalados."""
    installed = set(available)
    return lambda binary: f"/usr/bin/{binary}" if binary in installed else None


def test_prefers_ffplay_when_available():
    command = select_player("mp3", which=_which("ffplay", "mpv", "aplay"))

    assert command == ["/usr/bin/ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]


def test_falls_back_to_the_next_universal_player():
    command = select_player("mp3", which=_which("mpv"))

    assert command[0] == "/usr/bin/mpv"


def test_format_specific_players_are_skipped_for_other_formats():
    # aplay solo sabe de wav, así que para mp3 no sirve
    assert select_player("mp3", which=_which("aplay", "paplay")) is None
    assert select_player("wav", which=_which("aplay"))[0] == "/usr/bin/aplay"


def test_mpg123_only_answers_for_mp3():
    assert select_player("mp3", which=_which("mpg123"))[0] == "/usr/bin/mpg123"
    assert select_player("wav", which=_which("mpg123")) is None


def test_format_is_normalized():
    assert select_player(".WAV", which=_which("aplay")) is not None


def test_returns_none_when_nothing_is_installed():
    assert select_player("wav", which=_which()) is None


async def test_play_audio_is_a_noop_for_empty_audio():
    assert await play_audio(b"", "wav") is False


async def test_play_audio_reports_failure_without_a_player(monkeypatch):
    monkeypatch.setattr(
        "fluent_speak.infrastructure.audio.playback.select_player", lambda *a, **k: None
    )

    assert await play_audio(b"datos", "wav") is False


async def test_play_audio_passes_a_temp_file_and_cleans_it_up(monkeypatch):
    recorded: list[str] = []
    real_exec = asyncio.create_subprocess_exec

    async def spy(*args, **kwargs):
        recorded.extend(args)
        return await real_exec("/bin/true", **kwargs)

    monkeypatch.setattr(
        "fluent_speak.infrastructure.audio.playback.select_player",
        lambda *a, **k: ["/bin/true"],
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)

    assert await play_audio(b"datos-de-audio", "mp3") is True

    audio_path = Path(recorded[-1])
    assert audio_path.suffix == ".mp3"
    assert not audio_path.exists()  # el temporal se borra al terminar


@pytest.mark.parametrize("audio_format", ["wav", "mp3"])
async def test_play_audio_propagates_a_failing_player(monkeypatch, audio_format):
    monkeypatch.setattr(
        "fluent_speak.infrastructure.audio.playback.select_player",
        lambda *a, **k: ["/bin/false"],
    )

    assert await play_audio(b"datos", audio_format) is False
