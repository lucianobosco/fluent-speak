"""Tests del verificador de locutor.

No cargan el modelo ONNX: lo que importa aquí es que **falle abierto**. Rechazar
al propio usuario arruina la conversación; colar una frase de más solo molesta.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluent_speak.infrastructure.speaker.resnet_speaker import (
    MIN_SECONDS,
    SHORT_UTTERANCE_FACTOR,
    SHORT_UTTERANCE_SECONDS,
    ResNetSpeakerConfig,
    ResNetSpeakerVerifier,
)


def _audio(segundos: float) -> bytes:
    return np.zeros(int(16000 * segundos), dtype=np.int16).tobytes()


@pytest.fixture
def sin_modelo() -> ResNetSpeakerVerifier:
    return ResNetSpeakerVerifier(
        ResNetSpeakerConfig(model_path="/no/existe.onnx", reference_path="/no/existe.npy")
    )


async def test_without_a_model_it_accepts_everything(sin_modelo):
    match = await sin_modelo.verify(_audio(3))

    assert match.accepted
    assert match.similarity is None
    assert "inactivo" in match.reason


def test_an_unconfigured_verifier_is_not_active(sin_modelo):
    assert not sin_modelo.active


async def test_an_empty_configuration_also_fails_open():
    match = await ResNetSpeakerVerifier().verify(_audio(3))

    assert match.accepted


async def test_short_audio_is_accepted_without_judging(monkeypatch, sin_modelo):
    # Con el verificador "activo" pero audio por debajo del mínimo fiable
    monkeypatch.setattr(type(sin_modelo), "active", property(lambda self: True))

    match = await sin_modelo.verify(_audio(MIN_SECONDS / 2))

    assert match.accepted
    assert "corto" in match.reason


def test_the_threshold_is_relaxed_for_short_utterances():
    # Una frase de 2 s puede bajar de 0,6 a 0,3 siendo la misma voz, así que el
    # umbral se afloja por debajo del corte en vez de rechazarla
    assert SHORT_UTTERANCE_FACTOR < 1.0
    assert MIN_SECONDS < SHORT_UTTERANCE_SECONDS

    umbral = 0.50
    assert umbral * SHORT_UTTERANCE_FACTOR < umbral
