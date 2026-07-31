"""Sintetizar una respuesta para poder juzgarla de oído.

Es lo único de la interfaz que hace trabajo de verdad, y por eso va bajo
demanda y cacheado. La voz entra en la clave: si no, cambiar `config/voice.toml`
—que está montado justamente para poder tocarlo sin reconstruir— seguiría
devolviendo el audio de la voz vieja.
"""

from __future__ import annotations

import streamlit as st


def decir(texto: str) -> tuple[bytes | None, str]:
    from fluent_speak.voice import VoiceConfig

    config = VoiceConfig.load("config/voice.toml")
    return _sintetizar(texto, config.engine, config.voice, config.speed)


@st.cache_data(show_spinner=False, max_entries=64)
def _sintetizar(texto: str, motor: str, voz: str, velocidad: float) -> tuple[bytes | None, str]:
    """Los fallos NO se cachean: se dejan salir para que el llamador los muestre.

    Guardar un None por un corte de red dejaría esa muestra muda para siempre.
    """
    import asyncio

    from fluent_speak.voice import Voice, VoiceConfig

    if not texto.strip():
        return None, "mp3"
    habla = asyncio.run(Voice(VoiceConfig(engine=motor, voice=voz, speed=velocidad)).say(texto))
    return habla.audio or None, habla.format
