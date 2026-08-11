"""Box 2 tests with a fake engine: what is under test is the wiring, not Whisper."""

from __future__ import annotations

import numpy as np
import pytest

from fluent_speak.transcriber import RawAudio, Segment, Transcriber, TranscriberConfig


class MotorFalso:
    """Returns whatever it is told to and records how it was called."""

    def __init__(self, text: str = "hola que tal", idioma: str = "es"):
        self.text = text
        self.idioma = idioma
        self.llamadas: list[tuple[int, str | None]] = []

    def transcribe(self, pcm, language):
        self.llamadas.append((len(pcm) if hasattr(pcm, "__len__") else -1, language))
        if not self.text:
            return [], self.idioma
        return [Segment(0.0, 1.0, self.text)], self.idioma


def wav(segundos: float = 1.0) -> bytes:
    """A WAV of silence, to exercise the encoded-file path."""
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
def engine() -> MotorFalso:
    return MotorFalso()


async def test_it_returns_the_text(engine) -> None:
    r = await Transcriber(engine=engine).transcribe(wav())

    assert r.text == "hola que tal"
    assert not r.empty


async def test_raw_pcm_is_normalized_before_the_model(engine) -> None:
    """The recorder may hand over 48 kHz stereo because that was all the device
    accepted; the model only understands 16 kHz mono."""
    estereo = RawAudio(np.tile([100, 200], 48000).astype(np.int16).tobytes(), 48000, 2)

    r = await Transcriber(engine=engine).transcribe(estereo)

    samples, _ = engine.llamadas[0]
    assert samples == 16000  # one second, already converted
    assert r.audio_duration_s == pytest.approx(1.0)


async def test_the_configured_language_is_used(engine) -> None:
    await Transcriber(TranscriberConfig(language="es"), engine=engine).transcribe(wav())

    assert engine.llamadas[0][1] == "es"


async def test_the_call_can_override_the_language(engine) -> None:
    await Transcriber(TranscriberConfig(language="es"), engine=engine).transcribe(
        wav(), language="en"
    )

    assert engine.llamadas[0][1] == "en"


async def test_silence_gives_an_empty_result() -> None:
    t = Transcriber(engine=MotorFalso(text=""))

    r = await t.transcribe(wav())

    assert r.empty
    assert r.text == ""


async def test_it_measures_how_long_it_took(engine) -> None:
    r = await Transcriber(engine=engine).transcribe(wav())

    assert r.elapsed_s > 0


# ─── Diagnostics ─────────────────────────────────────────────────────


async def test_attempts_are_counted(engine) -> None:
    t = Transcriber(engine=engine)

    await t.transcribe(wav())
    await t.transcribe(wav())

    assert t.diagnostics.total == 2
    assert t.diagnostics.failed == 0


async def test_empty_results_are_counted_apart() -> None:
    t = Transcriber(engine=MotorFalso(text=""))

    await t.transcribe(wav())

    assert t.diagnostics.empty == 1
    assert t.diagnostics.empty_rate == 1.0


async def test_failures_are_recorded_and_reraised() -> None:
    class MotorRoto(MotorFalso):
        def transcribe(self, pcm, language):
            raise RuntimeError("sin modelo")

    t = Transcriber(engine=MotorRoto())

    with pytest.raises(RuntimeError, match="sin modelo"):
        await t.transcribe(wav())

    assert t.diagnostics.failed == 1
    assert t.diagnostics.history[-1].error is not None


async def test_the_summary_is_serializable(engine) -> None:
    t = Transcriber(engine=engine)
    await t.transcribe(wav())

    summary = t.diagnostics.summary()

    assert summary["total"] == 1
    assert "realtime_factor" in summary


def test_history_is_bounded() -> None:
    from fluent_speak.transcriber.diagnostics import Attempt, Diagnostics

    d = Diagnostics(max_history=3)
    for i in range(10):
        d.record(Attempt(1.0, 0.1, f"text {i}"))

    assert len(d.history) == 3
    assert d.total == 10  # the counters are not trimmed
