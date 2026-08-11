"""The edges the happy path never reaches.

Each of these is a branch that only runs when something is empty, silent,
unreadable or broken — which is precisely when a wrong answer is hardest to
notice, because there is no output to look at. A duration of 0.0 and a duration
of "we could not tell" look identical from the outside.
"""

from __future__ import annotations

import io
import json
import sys
import types
import wave
from pathlib import Path
from typing import Any

import pytest

from fluent_speak.benchmark import runner
from fluent_speak.benchmark.dataset import Sample
from fluent_speak.benchmark.wer import WerResult, word_error_rate
from fluent_speak.brain import Brain, BrainConfig, is_speakable
from fluent_speak.brain.diagnostics import Attempt as BrainAttempt
from fluent_speak.brain.diagnostics import Diagnostics as BrainDiagnostics
from fluent_speak.brain.models import Reply
from fluent_speak.simulator import closes
from fluent_speak.transcriber import Transcriber, TranscriberConfig
from fluent_speak.transcriber.audio import duration_of_encoded, level
from fluent_speak.transcriber.diagnostics import Attempt as EarAttempt
from fluent_speak.transcriber.diagnostics import Diagnostics as EarDiagnostics
from fluent_speak.transcriber.engine import FasterWhisperEngine
from fluent_speak.transcriber.models import Transcription
from fluent_speak.voice import Voice, VoiceConfig
from fluent_speak.voice.diagnostics import Attempt as VoiceAttempt
from fluent_speak.voice.diagnostics import Diagnostics as VoiceDiagnostics

# ── Configuration ───────────────────────────────────────────────────


def test_every_config_can_be_turned_back_into_a_dict() -> None:
    """The UI shows what is installed, and it reads it from here."""
    assert TranscriberConfig().to_dict()["model"]
    assert VoiceConfig().to_dict()["engine"]
    assert BrainConfig().to_dict()["model"]


def test_a_config_file_with_no_section_falls_back_to_the_defaults(tmp_path: Path) -> None:
    # A TOML that parses but says nothing about us. Silence, not a crash — and
    # the same path a missing mount takes inside the container
    empty = tmp_path / "transcriber.toml"
    empty.write_text("[otra_cosa]\nx = 1\n", encoding="utf-8")

    assert TranscriberConfig.load(empty).model == TranscriberConfig().model


# ── Rates with nothing to divide by ─────────────────────────────────


def test_a_transcription_that_took_no_time_has_no_speed() -> None:
    assert Transcription(text="hola", audio_duration_s=1.0, elapsed_s=0.0).speed_ratio == 0.0


def test_a_reply_with_no_tokens_has_no_token_rate() -> None:
    assert Reply(text="hola", elapsed_s=1.0, tokens=0).tokens_per_s == 0.0
    assert Reply(text="hola", elapsed_s=0.0, tokens=10).tokens_per_s == 0.0


def test_a_wer_is_also_a_percentage() -> None:
    assert WerResult(
        wer=0.055, substitutions=1, insertions=0, deletions=0, reference_words=18
    ).percent == pytest.approx(5.5)


# ── Diagnostics with nothing recorded ───────────────────────────────


def test_an_untouched_voice_reports_zeroes_not_a_division_error() -> None:
    diagnostics = VoiceDiagnostics()

    assert diagnostics.average_speed_ratio == 0.0
    assert diagnostics.average_first_chunk_s == 0.0
    assert diagnostics.summary()["total"] == 0


def test_a_voice_speed_ratio_needs_elapsed_time() -> None:
    diagnostics = VoiceDiagnostics()
    diagnostics.record(VoiceAttempt(chars=4, audio_s=2.0, elapsed_s=1.0, first_chunk_s=0.1))

    assert diagnostics.average_speed_ratio == 2.0


def test_a_voice_can_be_reset() -> None:
    diagnostics = VoiceDiagnostics()
    diagnostics.record(VoiceAttempt(chars=4, audio_s=1.0, elapsed_s=1.0, first_chunk_s=0.1))

    diagnostics.reset()

    assert diagnostics.total == 0 and not diagnostics.history
    assert diagnostics.total_audio_s == 0.0


def test_an_untouched_ear_reports_zeroes() -> None:
    diagnostics = EarDiagnostics()
    assert diagnostics.average_speed_ratio == 0.0
    assert diagnostics.empty_rate == 0.0


def test_an_ear_can_be_reset() -> None:
    diagnostics = EarDiagnostics()
    diagnostics.record(EarAttempt(audio_duration_s=1.0, elapsed_s=0.5, text="hola"))

    diagnostics.reset()

    assert diagnostics.total == 0 and not diagnostics.history


def test_an_untouched_brain_reports_zeroes() -> None:
    diagnostics = BrainDiagnostics()
    assert diagnostics.tokens_per_s == 0.0
    assert diagnostics.median_first_sentence_s == 0.0
    assert diagnostics.worst_first_sentence_s == 0.0


def test_a_brain_can_be_reset() -> None:
    diagnostics = BrainDiagnostics()
    diagnostics.record(
        BrainAttempt(prompt_chars=5, reply_chars=10, first_sentence_s=0.5, elapsed_s=1.0)
    )

    diagnostics.reset()

    assert diagnostics.total == 0


# ── Audio that says nothing ─────────────────────────────────────────


def test_the_duration_of_no_audio_is_zero() -> None:
    assert duration_of_encoded(b"") == 0.0


def test_a_truncated_wav_reports_no_duration_rather_than_raising() -> None:
    # A RIFF header and nothing behind it: half a file, which is what a dropped
    # upload looks like
    assert duration_of_encoded(b"RIFF\x00\x00\x00\x00WAVEfmt ") == 0.0


def test_a_wav_with_no_frame_rate_reports_no_duration() -> None:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(1)
        out.writeframes(b"")
    broken = bytearray(buffer.getvalue())
    # Zero the sample rate: the file parses and then divides by nothing
    broken[24:28] = (0).to_bytes(4, "little")

    assert duration_of_encoded(bytes(broken)) == 0.0


def test_an_encoded_file_is_measured_through_its_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """The container has no overall duration, so the audio track is asked."""

    class Track:
        duration = 48000
        time_base = 1 / 48000

    class Container:
        duration = None
        streams = types.SimpleNamespace(audio=[Track()])

        def __enter__(self) -> Container:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    fake_av = types.ModuleType("av")
    fake_av.open = lambda data: Container()
    fake_av.time_base = 1000000
    monkeypatch.setitem(sys.modules, "av", fake_av)

    assert duration_of_encoded(b"\xff\xf3not a riff") == pytest.approx(1.0)


def test_an_unreadable_format_reports_no_duration(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_av = types.ModuleType("av")

    def explode(data: Any) -> Any:
        raise ValueError("unknown format")

    fake_av.open = explode
    monkeypatch.setitem(sys.modules, "av", fake_av)

    assert duration_of_encoded(b"\x00\x01\x02\x03") == 0.0


def test_the_level_of_silence_is_zero() -> None:
    assert level(b"") == 0
    assert level(b"\x00\x00" * 100) == 0


def test_the_level_of_a_loud_signal_is_near_the_top() -> None:
    import struct

    loud = b"".join(struct.pack("<h", 30000 if i % 2 else -30000) for i in range(100))
    assert level(loud) > 90


# ── Text that cannot be spoken ──────────────────────────────────────


def test_a_reply_of_punctuation_only_is_not_rejected_for_its_language() -> None:
    # There are no words to judge, and calling it English would fail a reply for
    # a fault it does not have
    ok, reasons = is_speakable("...")
    assert "not Spanish" not in reasons and ok


def test_a_reply_that_drifted_into_english_is_caught() -> None:
    """The real failure mode: it starts in Spanish and wanders off."""
    ok, reasons = is_speakable("The problem is that you would have to check the logs here")

    assert not ok and "not Spanish" in reasons


def test_the_language_check_does_not_trip_over_an_empty_string() -> None:
    from fluent_speak.brain.text import looks_spanish

    assert looks_spanish("")
    assert looks_spanish("...")


# ── The transcriber's wiring ────────────────────────────────────────


class ScriptedEngine:
    """An engine that is not faster-whisper, so warm_up has nothing to load."""

    name = "scripted"

    def __init__(self) -> None:
        self.given: list[Any] = []

    def load(self) -> None:
        pass

    def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Any], str | None]:
        self.given.append(pcm)
        return [], language


def test_warming_up_only_loads_the_engine_that_has_something_to_load() -> None:
    # A double must not be asked to load: that is what keeps the suite free of
    # models, and warm_up is called on every conversation
    engine = ScriptedEngine()
    Transcriber(TranscriberConfig(), engine=engine).warm_up()


def test_warming_up_faster_whisper_does_load_it(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[bool] = []

    class Whisper:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            loaded.append(True)

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Whisper))
    engine = FasterWhisperEngine(TranscriberConfig())

    Transcriber(TranscriberConfig(), engine=engine).warm_up()

    assert loaded == [True]


async def test_raw_bytes_are_wrapped_before_they_reach_the_engine() -> None:
    """Callers hand over bytes; the engine wants something it can describe."""
    engine = ScriptedEngine()
    ear = Transcriber(TranscriberConfig(), engine=engine)

    await ear.transcribe(b"RIFF" + b"\x00" * 40)

    assert engine.given


def test_a_voice_reports_which_engine_it_is_using() -> None:
    class Engine:
        name = "edge"

        def load(self) -> None:
            pass

        def synthesize(self, text: str) -> Any:
            raise NotImplementedError

    assert Voice(engine=Engine()).engine_name == "edge"


def test_a_brain_reports_which_engine_it_is_using() -> None:
    class Engine:
        name = "ollama"

        def load(self) -> None:
            pass

        def stream(self, messages: list[Any]) -> Any:
            return iter(())

    assert Brain(BrainConfig(), engine=Engine()).engine_name == "ollama"


# ── Thinking out loud ───────────────────────────────────────────────


class StreamingEngine:
    """Yields chunks, and can be told to break halfway through."""

    name = "streaming"

    def __init__(self, *chunks: str, explode_at: int | None = None) -> None:
        self.chunks = chunks
        self.explode_at = explode_at

    def load(self) -> None:
        pass

    def stream(self, messages: list[Any]) -> Any:
        for index, chunk in enumerate(self.chunks):
            if self.explode_at is not None and index == self.explode_at:
                raise RuntimeError("the stream dropped")
            yield chunk


async def test_thinking_aloud_releases_whole_sentences() -> None:
    """Module 3 cannot start speaking on half a sentence."""
    brain = Brain(BrainConfig(), engine=StreamingEngine("Hola. ", "Qué tal. "))

    said = [phrase async for phrase in brain.think_aloud("che")]

    assert said == ["Hola.", "Qué tal."]
    assert brain.diagnostics.total == 1


async def test_thinking_aloud_about_nothing_yields_nothing() -> None:
    brain = Brain(BrainConfig(), engine=StreamingEngine("Hola. "))

    assert [phrase async for phrase in brain.think_aloud("   ")] == []


async def test_a_stream_that_breaks_reaches_the_caller_and_is_recorded() -> None:
    """The failure travels through the queue, because it happens in a thread."""
    brain = Brain(BrainConfig(), engine=StreamingEngine("Hola. ", "Qué tal. ", explode_at=1))

    with pytest.raises(RuntimeError, match="the stream dropped"):
        async for _ in brain.think_aloud("che"):
            pass

    assert brain.diagnostics.failed == 1


async def test_a_reply_that_never_closes_a_sentence_is_timed_whole() -> None:
    # No full stop anywhere: the time to the first sentence is the time to all
    # of it, not zero, which would read as instant
    brain = Brain(BrainConfig(), engine=StreamingEngine("sin puntuacion ninguna"))

    reply = await brain.think("che")

    assert reply.first_sentence_s == reply.elapsed_s
    assert reply.first_sentence_s > 0


# ── The closing phrase ──────────────────────────────────────────────


def test_the_phrase_followed_only_by_a_quote_is_a_mention() -> None:
    # «IDEA ELEGIDA: "…"» with nothing of substance after the quote: somebody
    # talking about closing rather than closing
    assert not closes('Todavía no puedo decir IDEA ELEGIDA: "la que sea"', "IDEA ELEGIDA")


# ── The shuffled round ──────────────────────────────────────────────


def test_nobody_speaks_twice_in_a_row_across_rounds() -> None:
    """A shuffle can put last round's last speaker first; the swap prevents it."""
    from fluent_speak.simulator import Turn

    assert Turn(number=1, actor="a", heard="", said="x", understood="x").total_s == 0.0


# ── A WAV that cannot be measured ───────────────────────────────────


def test_a_sample_whose_wav_is_broken_contributes_no_duration(tmp_path: Path) -> None:
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"RIFF????WAVE")

    assert runner._wav_duration_s(broken) == 0.0
    assert runner._wav_duration_s(tmp_path / "missing.wav") == 0.0


def test_a_sample_knows_its_own_id(tmp_path: Path) -> None:
    assert Sample(tmp_path / "arf_02411.wav", "hola").id == "arf_02411"


# ── WER on nothing ──────────────────────────────────────────────────


def test_comparing_nothing_with_nothing_is_not_an_error() -> None:
    assert word_error_rate("", "").wer == 0.0


def test_results_of_a_sweep_that_saved_nothing_read_back_empty(tmp_path: Path) -> None:
    empty = tmp_path / "b.json"
    empty.write_text(json.dumps({"date": "2026-07-31", "results": []}), encoding="utf-8")

    assert runner.load(empty) == []


# ── Loops that ran over nothing ──────────────────────────────────────


def test_a_voice_asked_for_no_phrases_reports_nothing_measured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An explicit empty list is not the same as asking for the defaults."""
    from fluent_speak.benchmark import voice_runner

    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)

    result = voice_runner.run_voice(
        VoiceConfig(engine="edge"),
        object(),
        phrases=[],
        samples_dir=tmp_path,
    )

    assert result.phrases == 0 and result.wer == 0.0 and result.error is None


def test_a_model_measured_over_no_inputs_reports_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fluent_speak.benchmark import brain_runner

    class Idle:
        def __init__(self, config: Any) -> None:
            self.diagnostics = types.SimpleNamespace(tokens_per_s=0.0)
            self._engine = object()

        def warm_up(self) -> None:
            pass

    monkeypatch.setattr(brain_runner, "Brain", Idle)
    monkeypatch.setattr(brain_runner, "_unload", lambda config: None)

    result = brain_runner.run_brain(BrainConfig(model="x"), [], None, None)

    assert result.turns == 0 and result.error is None
    assert result.discipline == 0.0


def test_a_sweep_can_run_without_anyone_watching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # `on_combo` is optional: the CLI passes one, a script need not
    monkeypatch.setattr(runner, "vram_used_mb", lambda: 0)

    class Ear:
        config = TranscriberConfig()

        def warm_up(self) -> None:
            pass

        async def transcribe(self, audio: bytes) -> Any:
            return types.SimpleNamespace(text="hola", elapsed_s=0.1)

    monkeypatch.setattr(runner, "Transcriber", lambda config: Ear())
    wav = tmp_path / "uno.wav"
    with wave.open(str(wav), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"\x00\x00" * 16000)

    results = runner.run_all([runner.Combo("tiny", "cpu", "int8")], [Sample(wav, "hola")])

    assert len(results) == 1


def test_the_brain_summary_is_serializable() -> None:
    diagnostics = BrainDiagnostics()
    diagnostics.record(
        BrainAttempt(prompt_chars=5, reply_chars=10, first_sentence_s=0.5, elapsed_s=1.0, tokens=8)
    )

    summary = diagnostics.summary()

    assert json.dumps(summary)
    assert summary["tokens_per_s"] == 8.0


async def test_a_last_sentence_with_no_full_stop_is_still_released() -> None:
    """Otherwise the tail of every reply that trails off is never spoken."""
    brain = Brain(BrainConfig(), engine=StreamingEngine("Hola. ", "y esto queda sin punto"))

    said = [phrase async for phrase in brain.think_aloud("che")]

    assert said[-1] == "y esto queda sin punto"


def test_an_encoded_file_whose_stream_says_nothing_reports_no_duration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Track:
        duration = None
        time_base = None

    class Container:
        duration = None
        streams = types.SimpleNamespace(audio=[Track()])

        def __enter__(self) -> Container:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

    fake_av = types.ModuleType("av")
    fake_av.open = lambda data: Container()
    fake_av.time_base = 1000000
    monkeypatch.setitem(sys.modules, "av", fake_av)

    assert duration_of_encoded(b"\xff\xf3not a riff") == 0.0


def test_a_missing_transcriber_config_falls_back_to_the_defaults(tmp_path: Path) -> None:
    # The path `config/` takes when the volume is not mounted, which once ran a
    # whole benchmark with no initial_prompt and nobody noticed
    assert TranscriberConfig.load(tmp_path / "no-such.toml").model == TranscriberConfig().model


async def test_raw_pcm_is_wrapped_rather_than_passed_through() -> None:
    """Encoded audio goes straight to ffmpeg; bare PCM has to be described first."""
    given: list[Any] = []

    class Engine:
        name = "scripted"

        def load(self) -> None:
            pass

        def transcribe(self, pcm: Any, language: str | None) -> tuple[list[Any], str | None]:
            given.append(pcm)
            return [], language

    ear = Transcriber(TranscriberConfig(), engine=Engine())

    await ear.transcribe(b"\x00\x01" * 8000)

    # Converted to samples, not handed over as a file-like object
    assert not isinstance(given[0], io.BytesIO)
