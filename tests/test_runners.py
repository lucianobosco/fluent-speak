"""The three measurement loops, and the rules that pick a winner.

These are the numbers RESULTS.md reports and the profile shows off, so what is
under test is the arithmetic and the bookkeeping: a WER averaged over the wrong
denominator, a load time folded into the transcription time, a VRAM figure that
belongs to another model. Every one of those looks plausible and is wrong.

Nothing heavy runs: the transcriber, the voice and the brain are all doubles.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fluent_speak.benchmark import brain_runner, runner, voice_runner
from fluent_speak.benchmark.dataset import Sample, load_openslr, total_duration_s
from fluent_speak.brain import BrainConfig
from fluent_speak.transcriber import TranscriberConfig
from fluent_speak.voice import VoiceConfig


def _wav(path: Path, seconds: float = 1.0, rate: int = 16000) -> Path:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(rate * seconds))
    return path


# ── The dataset ─────────────────────────────────────────────────────


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Path]:
    """Three WAVs and an index that mentions a fourth which is not there."""
    audio = tmp_path / "audio"
    audio.mkdir()
    for name in ("uno", "dos", "tres"):
        _wav(audio / f"{name}.wav")
    index = tmp_path / "index.tsv"
    index.write_text(
        "uno\tprimera frase\n"
        "dos\tsegunda frase\n"
        "\n"  # blank lines happen in the real file
        "malformada\n"  # and so do lines with no transcription
        "tres\ttercera frase\n"
        "cuatro\tno está el audio\n",
        encoding="utf-8",
    )
    return audio, index


def test_only_samples_whose_audio_exists_are_loaded(corpus: tuple[Path, Path]) -> None:
    audio, index = corpus

    samples = load_openslr(audio, index)

    assert [s.id for s in samples] == ["uno", "dos", "tres"]
    assert samples[0].reference == "primera frase"


def test_the_same_seed_gives_the_same_subset(corpus: tuple[Path, Path]) -> None:
    """Otherwise two runs are measured over different audio and compare nothing."""
    audio, index = corpus

    first = load_openslr(audio, index, limit=2)
    again = load_openslr(audio, index, limit=2)

    assert [s.id for s in first] == [s.id for s in again]
    assert len(first) == 2


def test_a_limit_beyond_the_corpus_returns_all_of_it(corpus: tuple[Path, Path]) -> None:
    audio, index = corpus
    assert len(load_openslr(audio, index, limit=99)) == 3


def test_the_total_duration_adds_the_audio_up(corpus: tuple[Path, Path]) -> None:
    audio, index = corpus
    assert total_duration_s(load_openslr(audio, index)) == pytest.approx(3.0)


def test_a_file_that_is_not_a_wav_is_skipped_not_fatal(tmp_path: Path) -> None:
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a wav at all")
    assert total_duration_s([Sample(broken, "algo")]) == 0.0


# ── The transcriber sweep ───────────────────────────────────────────


class FakeTranscriber:
    """Answers a scripted transcription per sample."""

    def __init__(self, *texts: str, fails: bool = False) -> None:
        self.texts = list(texts)
        self.fails = fails
        self.warmed = 0
        self.config = TranscriberConfig()

    def warm_up(self) -> None:
        if self.fails:
            raise RuntimeError("CUDA out of memory")
        self.warmed += 1

    async def transcribe(self, audio: bytes) -> Any:
        text = self.texts.pop(0) if self.texts else "lo que sea"
        return type("T", (), {"text": text, "elapsed_s": 0.1})()


@pytest.fixture
def no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report a card with nothing on it, so VRAM arithmetic is predictable."""
    monkeypatch.setattr(runner, "vram_used_mb", lambda: 0)


def test_a_combination_is_measured_over_every_sample(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    audio, index = corpus
    samples = load_openslr(audio, index)
    ear = FakeTranscriber("primera frase", "segunda frase", "tercera frase")
    monkeypatch.setattr(runner, "Transcriber", lambda config: ear)

    result = runner.run_combo(runner.Combo("small", "cpu", "int8"), samples)

    assert result.samples == 3
    assert result.wer == 0.0  # every one came back word for word
    assert result.audio_s == pytest.approx(3.0)
    assert len(result.transcriptions) == 3
    assert result.transcriptions[0] == {
        "id": "uno",
        "reference": "primera frase",
        "transcribed": "primera frase",
        "wer": 0.0,
    }


def test_the_wer_is_averaged_over_the_samples(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    audio, index = corpus
    samples = load_openslr(audio, index)
    # One word wrong out of two, in one of three samples
    ear = FakeTranscriber("primera cosa", "segunda frase", "tercera frase")
    monkeypatch.setattr(runner, "Transcriber", lambda config: ear)

    result = runner.run_combo(runner.Combo("small", "cpu", "int8"), samples)

    assert result.wer == pytest.approx(0.5 / 3)


def test_the_load_time_is_not_folded_into_the_transcription_time(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    """Loading is paid once per process; blending it in would flatter short runs."""
    audio, index = corpus
    ear = FakeTranscriber()
    monkeypatch.setattr(runner, "Transcriber", lambda config: ear)

    result = runner.run_combo(runner.Combo("small", "cpu", "int8"), load_openslr(audio, index))

    assert ear.warmed == 1
    assert result.elapsed_s == pytest.approx(0.3)  # three samples at 0.1 s


def test_progress_is_reported_per_sample(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    audio, index = corpus
    monkeypatch.setattr(runner, "Transcriber", lambda config: FakeTranscriber())
    seen: list[tuple[int, int]] = []

    runner.run_combo(
        runner.Combo("small", "cpu", "int8"),
        load_openslr(audio, index),
        on_progress=lambda done, total: seen.append((done, total)),
    )

    assert seen == [(1, 3), (2, 3), (3, 3)]


def test_a_combination_that_will_not_load_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    """One broken combination must not stop the sweep."""
    audio, index = corpus
    monkeypatch.setattr(runner, "Transcriber", lambda config: FakeTranscriber(fails=True))

    result = runner.run_combo(
        runner.Combo("large-v3", "cuda", "float16"), load_openslr(audio, index)
    )

    assert result.error == "RuntimeError: CUDA out of memory"
    assert result.samples == 0
    # Its WER stays at 0, which would be the best score in the sweep — so what
    # keeps it from winning is `pick_winner` refusing anything with an error or
    # no samples, not the number itself
    assert result.wer == 0.0
    assert runner.pick_winner([result]) == (None, "No combination managed to run.")


def test_the_vram_is_what_this_combination_added(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path]
) -> None:
    audio, index = corpus
    readings = iter([500, 1556])
    monkeypatch.setattr(runner, "vram_used_mb", lambda: next(readings))
    monkeypatch.setattr(runner, "Transcriber", lambda config: FakeTranscriber())

    result = runner.run_combo(runner.Combo("small", "cpu", "int8"), load_openslr(audio, index))

    assert result.vram_mb == 1056


def test_every_combination_is_walked_in_turn(
    monkeypatch: pytest.MonkeyPatch, corpus: tuple[Path, Path], no_gpu: None
) -> None:
    audio, index = corpus
    monkeypatch.setattr(runner, "Transcriber", lambda config: FakeTranscriber())
    combos = [runner.Combo("tiny", "cpu", "int8"), runner.Combo("small", "cpu", "int8")]
    seen: list[str] = []

    results = runner.run_all(
        combos,
        load_openslr(audio, index),
        on_combo=lambda combo, result: seen.append(combo.model),
    )

    assert [r.model for r in results] == ["tiny", "small"]
    assert seen == ["tiny", "small"]


def test_vram_without_a_card_reads_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_smi(*args: Any, **kwargs: Any) -> Any:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(runner.subprocess, "run", no_smi)
    assert runner.vram_used_mb() == 0


def test_vram_reads_the_first_card(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *a, **k: type("P", (), {"stdout": "1056\n2048\n"})(),
    )
    assert runner.vram_used_mb() == 1056


# ── The transcriber's rule ──────────────────────────────────────────


def _combo_result(label: str, wer: float, s_per_audio: float, **extra: Any) -> runner.ComboResult:
    result = runner.ComboResult(model=label, device="cpu", compute_type="int8", wer=wer, **extra)
    result.samples = extra.get("samples", 1)
    result.audio_s = 1.0
    result.elapsed_s = s_per_audio
    return result


def test_the_fastest_under_the_ceiling_wins() -> None:
    slow_and_good = _combo_result("turbo", wer=0.02, s_per_audio=0.05)
    fast_and_good = _combo_result("small", wer=0.055, s_per_audio=0.03)

    winner, reason = runner.pick_winner([slow_and_good, fast_and_good], max_wer=0.10)

    assert winner is fast_and_good
    assert "small" in reason and "under 10%" in reason


def test_a_combination_over_the_ceiling_cannot_win_however_fast() -> None:
    hopeless = _combo_result("tiny", wer=0.19, s_per_audio=0.01)
    usable = _combo_result("turbo", wer=0.02, s_per_audio=0.05)

    winner, reason = runner.pick_winner([hopeless, usable], max_wer=0.10)

    assert winner is usable
    assert "1 were left out for high error" in reason


def test_with_nothing_under_the_ceiling_there_is_no_winner() -> None:
    """Better to say so than to crown the least bad one."""
    winner, reason = runner.pick_winner([_combo_result("tiny", wer=0.19, s_per_audio=0.01)])

    assert winner is None
    assert "most faithful" in reason and "tiny" in reason


def test_a_combination_that_never_ran_is_not_a_candidate() -> None:
    broken = _combo_result("large-v3", wer=0.0, s_per_audio=0.0, error="OutOfMemory")

    winner, reason = runner.pick_winner([broken])

    assert winner is None
    assert "No combination managed to run" in reason


def test_results_survive_a_round_trip_through_json(tmp_path: Path) -> None:
    saved = runner.save([_combo_result("small", wer=0.055, s_per_audio=0.03)], tmp_path / "b.json")

    assert json.loads(saved.read_text(encoding="utf-8"))["date"]
    assert [r.model for r in runner.load(saved)] == ["small"]


def test_saving_creates_the_folder_it_needs(tmp_path: Path) -> None:
    saved = runner.save([], tmp_path / "deep" / "down" / "b.json")
    assert saved.is_file()


# ── The voice sweep ─────────────────────────────────────────────────


class FakeVoiceEngine:
    def __init__(self, config: VoiceConfig) -> None:
        self.config = config
        self.warmed = 0

    def warm_up(self) -> None:
        self.warmed += 1

    async def say(self, text: str) -> Any:
        return type(
            "S",
            (),
            {
                "audio": b"RIFF" + text.encode(),
                "format": "mp3",
                "duration_s": 1.0,
                "elapsed_s": 0.2,
                "first_chunk_s": 0.05,
            },
        )()


def test_a_voice_is_measured_by_what_comes_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A known text is said, transcribed back and compared with the original."""
    monkeypatch.setattr(voice_runner, "Voice", FakeVoiceEngine)
    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)
    ear = FakeTranscriber(*voice_runner.PHRASES)  # heard perfectly

    result = voice_runner.run_voice(
        VoiceConfig(engine="edge", voice="es-AR-TomasNeural"),
        ear,
        samples_dir=tmp_path,
    )

    assert result.wer == 0.0
    assert result.phrases == len(voice_runner.PHRASES)
    assert result.first_chunk_s == pytest.approx(0.05)
    assert result.english_ok == result.english_total


def test_the_english_terms_a_voice_loses_are_named(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The column that decides: a voice that mangles "deploy" is unusable here."""
    monkeypatch.setattr(voice_runner, "Voice", FakeVoiceEngine)
    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)
    # Everything comes back, except that "deploy" turns into something else
    mangled = [p.replace("deploy", "de ploi") for p in voice_runner.PHRASES]

    result = voice_runner.run_voice(
        VoiceConfig(engine="piper", voice="data/voices/es_ES-carlfm-x_low.onnx"),
        FakeTranscriber(*mangled),
        phrases=voice_runner.PHRASES,
        samples_dir=tmp_path,
    )

    assert "deploy" in result.english_lost
    assert result.english_ok < result.english_total


def test_two_samples_are_kept_per_voice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A statement and a question: the WER judges the first, the ear the second."""
    monkeypatch.setattr(voice_runner, "Voice", FakeVoiceEngine)
    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)

    result = voice_runner.run_voice(
        VoiceConfig(engine="edge", voice="es-AR-TomasNeural"),
        FakeTranscriber(),
        samples_dir=tmp_path,
    )

    assert Path(result.sample_path).is_file()
    assert Path(result.question_sample_path).is_file()
    assert "question" in result.question_sample_path


def test_a_voice_with_a_speaker_id_says_so_in_its_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(voice_runner, "Voice", FakeVoiceEngine)
    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)

    result = voice_runner.run_voice(
        VoiceConfig(engine="piper", voice="data/voices/es_ES-sharvard-medium.onnx", speaker=1),
        FakeTranscriber(),
        samples_dir=tmp_path,
    )

    assert "-1" in Path(result.sample_path).name
    assert result.label == "piper · es_ES-sharvard-medium#1"


def test_a_voice_engine_that_breaks_is_recorded_not_raised(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Broken(FakeVoiceEngine):
        async def say(self, text: str) -> Any:
            raise RuntimeError("no such voice")

    monkeypatch.setattr(voice_runner, "Voice", Broken)
    monkeypatch.setattr(voice_runner, "vram_used_mb", lambda: 0)

    result = voice_runner.run_voice(
        VoiceConfig(engine="piper", voice="x.onnx"),
        FakeTranscriber(),
        samples_dir=tmp_path,
    )

    assert result.error == "RuntimeError: no such voice"
    assert result.phrases == 0


def test_an_unmeasured_voice_has_no_english_ratio() -> None:
    assert voice_runner.VoiceResult(engine="edge", voice="x").english_ratio == 0.0
    assert voice_runner.VoiceResult(engine="edge", voice="x").speed_ratio == 0.0


def test_the_ear_of_the_voice_sweep_is_the_configured_transcriber() -> None:
    assert voice_runner.default_transcriber().config.model


# ── The voice rule ──────────────────────────────────────────────────


def _voice_result(voice: str, wer: float, first: float, **extra: Any) -> voice_runner.VoiceResult:
    return voice_runner.VoiceResult(
        engine="edge", voice=voice, wer=wer, first_chunk_s=first, phrases=8, **extra
    )


def test_the_quickest_to_start_among_the_intelligible_wins() -> None:
    quick = _voice_result("es-AR-TomasNeural", wer=0.014, first=0.29)
    slower = _voice_result("es-AR-ElenaNeural", wer=0.025, first=0.31)

    winner, reason = voice_runner.pick_winner([quick, slower], max_wer=0.05)

    assert winner is quick
    assert "0.29s" in reason


def test_on_a_tie_the_lighter_one_wins() -> None:
    heavy = _voice_result("xtts", wer=0.02, first=0.30, vram_mb=1800)
    light = _voice_result("es-AR-TomasNeural", wer=0.02, first=0.301, vram_mb=0)

    winner, _ = voice_runner.pick_winner([heavy, light], max_wer=0.05)

    assert winner is light


def test_a_voice_that_cannot_be_understood_cannot_win() -> None:
    winner, reason = voice_runner.pick_winner(
        [_voice_result("es_ES-carlfm-x_low", wer=0.086, first=0.01)], max_wer=0.05
    )

    assert winner is None
    assert "most intelligible" in reason


def test_a_voice_engine_that_never_ran_is_not_a_candidate() -> None:
    winner, reason = voice_runner.pick_winner(
        [voice_runner.VoiceResult(engine="piper", voice="x", error="missing")]
    )

    assert winner is None
    assert "No engine managed to run" in reason


def test_voice_results_survive_a_round_trip_through_json(tmp_path: Path) -> None:
    saved = voice_runner.save(
        [_voice_result("es-AR-TomasNeural", wer=0.014, first=0.29)], tmp_path / "v.json"
    )
    assert [r.voice for r in voice_runner.load(saved)] == ["es-AR-TomasNeural"]


# ── The brain sweep ─────────────────────────────────────────────────


class FakeBrainEngine:
    """A brain that answers from a script and reports its own diagnostics."""

    replies: ClassVar[list[str]] = []

    def __init__(self, config: BrainConfig) -> None:
        self.config = config
        self.forgotten = 0
        self._engine = type("E", (), {"vram_mb": lambda self: 5120, "unload": lambda self: None})()
        self.diagnostics = type("D", (), {"tokens_per_s": 42.0})()

    def warm_up(self) -> None:
        pass

    def forget(self) -> None:
        self.forgotten += 1

    async def think(self, text: str) -> Any:
        reply = FakeBrainEngine.replies.pop(0) if FakeBrainEngine.replies else "Bien, dale."
        return type("R", (), {"text": reply, "first_sentence_s": 0.5, "tokens_per_s": 42.0})()


@pytest.fixture
def brain_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(brain_runner, "Brain", FakeBrainEngine)
    monkeypatch.setattr(brain_runner, "_unload", lambda config: None)
    FakeBrainEngine.replies = []


def test_the_dirty_input_is_the_phrase_after_a_round_trip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Not clean text: this is what the model will really be handed."""
    voice = FakeVoiceEngine(VoiceConfig(engine="edge"))
    ear = FakeTranscriber("tocá el basquet")

    inputs = brain_runner.dirty_inputs(
        voice,
        ear,
        phrases=["tocá el bucket"],
        cache=tmp_path / "dirty.json",
    )

    assert inputs == [{"said": "tocá el bucket", "understood": "tocá el basquet", "wer": 0.3333}]


def test_the_dirty_input_is_cached_so_models_are_compared_over_the_same_thing(
    tmp_path: Path,
) -> None:
    cache = tmp_path / "dirty.json"
    cache.write_text(json.dumps([{"said": "a", "understood": "b", "wer": 1.0}]), encoding="utf-8")

    inputs = brain_runner.dirty_inputs(None, None, cache=cache)

    assert inputs == [{"said": "a", "understood": "b", "wer": 1.0}]


def test_the_dirty_input_can_be_built_without_a_cache(tmp_path: Path) -> None:
    inputs = brain_runner.dirty_inputs(
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber("igual"),
        phrases=["igual"],
        cache=None,
    )

    assert inputs[0]["wer"] == 0.0


def test_a_model_is_measured_over_every_input(brain_bench: None) -> None:
    inputs = [{"understood": "una pregunta"}, {"understood": "otra pregunta"}]
    FakeBrainEngine.replies = ["Primera frase. Segunda.", "Otra respuesta corta."]

    result = brain_runner.run_brain(
        BrainConfig(model="llama3.1:8b"),
        inputs,
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber("Primera frase. Segunda.", "Otra respuesta corta."),
    )

    assert result.turns == 2
    assert result.discipline == 1.0
    assert result.first_sentence_median_s == 0.5
    assert result.tokens_per_s == 42.0
    assert result.vram_mb == 5120
    assert result.samples[0]["input"] == "una pregunta"


def test_each_turn_starts_with_no_history(brain_bench: None) -> None:
    """What is measured is the model, not how it holds up in a long conversation."""
    built: list[FakeBrainEngine] = []

    class Counted(FakeBrainEngine):
        def __init__(self, config: BrainConfig) -> None:
            super().__init__(config)
            built.append(self)

    import fluent_speak.benchmark.brain_runner as module

    module.Brain = Counted
    brain_runner.run_brain(
        BrainConfig(model="x"),
        [{"understood": "una"}, {"understood": "otra"}],
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber(),
    )

    assert built[0].forgotten == 2
    module.Brain = FakeBrainEngine


def test_a_reply_that_cannot_be_spoken_costs_discipline(brain_bench: None) -> None:
    FakeBrainEngine.replies = ["- una lista\n- con viñetas"]

    result = brain_runner.run_brain(
        BrainConfig(model="x"),
        [{"understood": "una"}],
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber(),
    )

    assert result.discipline == 0.0
    assert "markdown" in result.samples[0]["discipline"]


def test_an_empty_reply_is_not_sent_to_the_voice(brain_bench: None) -> None:
    # The reasoning models spend the whole budget thinking and answer nothing
    FakeBrainEngine.replies = [""]

    result = brain_runner.run_brain(
        BrainConfig(model="qwen3.5:4b"),
        [{"understood": "una"}],
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber(),
    )

    assert result.samples[0]["understood_back"] == ""
    assert result.speakable_wer == 0.0


def test_a_model_that_breaks_is_recorded_not_raised(brain_bench: None) -> None:
    class Broken(FakeBrainEngine):
        def warm_up(self) -> None:
            raise RuntimeError("model not found")

    import fluent_speak.benchmark.brain_runner as module

    module.Brain = Broken
    result = brain_runner.run_brain(
        BrainConfig(model="inventado"),
        [{"understood": "una"}],
        FakeVoiceEngine(VoiceConfig(engine="edge")),
        FakeTranscriber(),
    )
    module.Brain = FakeBrainEngine

    assert result.error == "RuntimeError: model not found"
    assert result.turns == 0


def test_the_model_is_taken_off_the_card_afterwards(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without this the next one starts on a half-occupied card and measures worse."""
    unloaded: list[str] = []

    class Engine:
        def unload(self) -> None:
            unloaded.append("yes")

    monkeypatch.setattr("fluent_speak.brain.engines.build", lambda config: Engine())

    brain_runner._unload(BrainConfig(model="llama3.1:8b"))

    assert unloaded == ["yes"]


def test_an_engine_that_cannot_be_unloaded_is_not_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fluent_speak.brain.engines.build", lambda config: object())
    assert brain_runner._unload(BrainConfig(model="x")) is None


def test_the_vram_of_an_engine_that_cannot_report_it_is_zero() -> None:
    brain = type("B", (), {"_engine": object()})()
    assert brain_runner._engine_vram(brain) == 0


# ── The brain rule ──────────────────────────────────────────────────


def _brain_result(model: str, first: float, discipline: float, wer: float, **extra: Any) -> Any:
    return brain_runner.BrainResult(
        model=model,
        first_sentence_median_s=first,
        discipline=discipline,
        speakable_wer=wer,
        turns=16,
        **extra,
    )


def test_the_quickest_to_speak_among_those_that_pass_wins() -> None:
    passes = _brain_result("llama3.1:8b", first=0.75, discipline=1.0, wer=0.014)
    slower = _brain_result("gemma3:12b", first=0.95, discipline=1.0, wer=0.02)

    winner, reason = brain_runner.pick_winner([passes, slower])

    assert winner is passes
    assert "0.75s to the first sentence" in reason


def test_on_a_tie_in_waiting_the_lighter_model_wins() -> None:
    heavy = _brain_result("gemma3:12b", first=0.75, discipline=1.0, wer=0.01, vram_mb=8000)
    light = _brain_result("llama3.1:8b", first=0.751, discipline=1.0, wer=0.01, vram_mb=5000)

    winner, _ = brain_runner.pick_winner([heavy, light])

    assert winner is light


def test_each_of_the_three_filters_can_rule_a_model_out() -> None:
    slow = _brain_result("qwen3:8b", first=3.0, discipline=1.0, wer=0.01)
    sloppy = _brain_result("gemma3:4b", first=0.5, discipline=0.88, wer=0.01)
    unspeakable = _brain_result("qwen2.5:7b", first=0.57, discipline=1.0, wer=0.055)

    winner, reason = brain_runner.pick_winner([slow, sloppy, unspeakable])

    assert winner is None
    # And the reason says what each one failed at, not just that nobody passed
    assert "qwen3:8b (3.00s)" in reason
    assert "gemma3:4b (88% discipline)" in reason
    assert "qwen2.5:7b (5.5% WER)" in reason


def test_a_model_that_never_ran_is_not_a_candidate() -> None:
    winner, reason = brain_runner.pick_winner(
        [brain_runner.BrainResult(model="x", error="not found")]
    )

    assert winner is None
    assert "No model managed to run" in reason


def test_brain_results_survive_a_round_trip_through_json(tmp_path: Path) -> None:
    saved = brain_runner.save(
        [_brain_result("llama3.1:8b", first=0.75, discipline=1.0, wer=0.014)], tmp_path / "b.json"
    )
    assert [r.model for r in brain_runner.load(saved)] == ["llama3.1:8b"]
    assert brain_runner.BrainResult(model="llama3.1:8b").label == "llama3.1:8b"


def test_the_ear_and_mouth_of_the_brain_sweep_are_the_configured_ones() -> None:
    ear, mouth = brain_runner.default_ears_and_mouth()
    assert ear.config.model and mouth.config.engine
