"""Tests de la caja 2 con un motor de mentira: se prueba el cableado, no Whisper."""

from __future__ import annotations

import numpy as np
import pytest

from fluent_speak.transcriber import RawAudio, Segment, Transcriber, TranscriberConfig


class MotorFalso:
    """Devuelve lo que se le diga y anota con qué lo llamaron."""

    def __init__(self, texto: str = "hola que tal", idioma: str = "es"):
        self.texto = texto
        self.idioma = idioma
        self.llamadas: list[tuple[int, str | None]] = []

    def transcribe(self, pcm, language):
        self.llamadas.append((len(pcm) if hasattr(pcm, "__len__") else -1, language))
        if not self.texto:
            return [], self.idioma
        return [Segment(0.0, 1.0, self.texto)], self.idioma


def wav(segundos: float = 1.0) -> bytes:
    """Un WAV de silencio, para pasar por el camino de fichero codificado."""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.zeros(int(16000 * segundos), dtype=np.int16).tobytes())
    return buf.getvalue()


@pytest.fixture
def motor() -> MotorFalso:
    return MotorFalso()


async def test_it_returns_the_text(motor):
    r = await Transcriber(engine=motor).transcribe(wav())

    assert r.text == "hola que tal"
    assert not r.empty


async def test_raw_pcm_is_normalized_before_the_model(motor):
    """El grabador puede entregar estéreo a 48 kHz porque es lo único que
    aceptaba el dispositivo; el modelo solo entiende mono a 16 kHz."""
    estereo = RawAudio(np.tile([100, 200], 48000).astype(np.int16).tobytes(), 48000, 2)

    r = await Transcriber(engine=motor).transcribe(estereo)

    muestras, _ = motor.llamadas[0]
    assert muestras == 16000  # un segundo ya convertido
    assert r.audio_duration_s == pytest.approx(1.0)


async def test_the_configured_language_is_used(motor):
    await Transcriber(TranscriberConfig(language="es"), engine=motor).transcribe(wav())

    assert motor.llamadas[0][1] == "es"


async def test_the_call_can_override_the_language(motor):
    await Transcriber(TranscriberConfig(language="es"), engine=motor).transcribe(
        wav(), language="en"
    )

    assert motor.llamadas[0][1] == "en"


async def test_silence_gives_an_empty_result():
    t = Transcriber(engine=MotorFalso(texto=""))

    r = await t.transcribe(wav())

    assert r.empty
    assert r.text == ""


async def test_it_measures_how_long_it_took(motor):
    r = await Transcriber(engine=motor).transcribe(wav())

    assert r.elapsed_s > 0


# ─── Diagnóstico ─────────────────────────────────────────────────────


async def test_attempts_are_counted(motor):
    t = Transcriber(engine=motor)

    await t.transcribe(wav())
    await t.transcribe(wav())

    assert t.diagnostics.total == 2
    assert t.diagnostics.failed == 0


async def test_empty_results_are_counted_apart():
    t = Transcriber(engine=MotorFalso(texto=""))

    await t.transcribe(wav())

    assert t.diagnostics.empty == 1
    assert t.diagnostics.empty_rate == 1.0


async def test_failures_are_recorded_and_reraised():
    class MotorRoto(MotorFalso):
        def transcribe(self, pcm, language):
            raise RuntimeError("sin modelo")

    t = Transcriber(engine=MotorRoto())

    with pytest.raises(RuntimeError, match="sin modelo"):
        await t.transcribe(wav())

    assert t.diagnostics.failed == 1
    assert t.diagnostics.history[-1].error is not None


async def test_the_summary_is_serializable(motor):
    t = Transcriber(engine=motor)
    await t.transcribe(wav())

    resumen = t.diagnostics.summary()

    assert resumen["total"] == 1
    assert "veces_tiempo_real" in resumen


def test_history_is_bounded():
    from fluent_speak.transcriber.diagnostics import Attempt, Diagnostics

    d = Diagnostics(max_history=3)
    for i in range(10):
        d.record(Attempt(1.0, 0.1, f"texto {i}"))

    assert len(d.history) == 3
    assert d.total == 10  # los contadores no se recortan
