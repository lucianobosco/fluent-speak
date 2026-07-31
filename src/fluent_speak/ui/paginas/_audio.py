"""Synthesize a reply so it can be judged by ear.

This is the only part of the interface that does real work, which is why it runs
on demand and cached. The voice is part of the cache key: otherwise changing
`config/voice.toml` — which is mounted precisely so it can be edited without
rebuilding — would keep returning the audio of the old voice.
"""

from __future__ import annotations

import streamlit as st


def speak(text: str) -> tuple[bytes | None, str]:
    from fluent_speak.voice import VoiceConfig

    config = VoiceConfig.load("config/voice.toml")
    return _synthesize(text, config.engine, config.voice, config.speed)


@st.cache_data(show_spinner=False, max_entries=64)
def _synthesize(text: str, engine: str, voice: str, speed: float) -> tuple[bytes | None, str]:
    """Failures are NOT cached: they are let through so the caller can show them.

    Storing a None because of a network outage would leave that sample mute
    forever.
    """
    import asyncio

    from fluent_speak.voice import Voice, VoiceConfig

    if not text.strip():
        return None, "mp3"
    speech = asyncio.run(Voice(VoiceConfig(engine=engine, voice=voice, speed=speed)).say(text))
    return speech.audio or None, speech.format
