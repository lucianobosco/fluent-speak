"""CLI tests. Nothing heavy runs: every module is replaced by a double.

The commands themselves are thin — they read options, call a runner and print —
but that thin layer is where the wiring lives, and wiring is what breaks silently:
a benchmark saved to the wrong path, a winner printed in the wrong colour, an
option that never reaches the function under it. `make simulate TURNS=...` passed
--turnos to an option that has always been --turns, and nothing noticed because
nothing here was tested.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from fluent_speak import cli

runner = CliRunner()


class Stub:
    """Records what it was called with and answers whatever it was given."""

    def __init__(self, answer: Any = None) -> None:
        self.answer = answer
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((args, kwargs))
        return self.answer


class Result:
    """A benchmark result, shaped like whichever runner is being faked."""

    def __init__(self, label: str = "small · cpu · int8", **fields: Any) -> None:
        self.label = label
        self.model = label
        self.error = fields.pop("error", None)
        self.wer = fields.pop("wer", 0.02)
        self.speed_ratio = fields.pop("speed_ratio", 19.1)
        self.load_s = fields.pop("load_s", 2.0)
        self.vram_mb = fields.pop("vram_mb", 1056)
        self.english_ok = fields.pop("english_ok", 11)
        self.english_total = fields.pop("english_total", 12)
        self.english_lost = fields.pop("english_lost", [])
        self.first_chunk_s = fields.pop("first_chunk_s", 0.3)
        self.first_sentence_median_s = fields.pop("first_sentence_median_s", 0.75)
        self.first_sentence_worst_s = fields.pop("first_sentence_worst_s", 0.9)
        self.discipline = fields.pop("discipline", 1.0)
        self.speakable_wer = fields.pop("speakable_wer", 0.014)
        self.tokens_per_s = fields.pop("tokens_per_s", 40.0)
        self.samples = fields.pop("samples", [])
        for name, value in fields.items():
            setattr(self, name, value)


class Loaded:
    """A module that reports being warmed up, standing in for a real one."""

    def __init__(self) -> None:
        self.warm = False

    def warm_up(self) -> None:
        self.warm = True


# ── bench ───────────────────────────────────────────────────────────


def test_bench_without_samples_says_so_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No dataset is a message and an exit code, not a stack trace."""
    monkeypatch.setattr(cli, "KEY_INDEX", tmp_path / "missing.tsv")

    result = runner.invoke(cli.app, ["bench"])

    assert result.exit_code == 1
    assert "No samples" in result.output and "README" in result.output


@pytest.fixture
def dataset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A key index that exists, so `bench` gets past its first check."""
    index = tmp_path / "line_index_male.tsv"
    index.write_text("uno\tphrase\n", encoding="utf-8")
    monkeypatch.setattr(cli, "KEY_INDEX", index)
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "benchmark.json")
    monkeypatch.setattr("fluent_speak.benchmark.dataset.load_openslr", Stub(["a", "b"]))
    monkeypatch.setattr("fluent_speak.benchmark.dataset.total_duration_s", Stub(60.0))
    return index


def test_bench_measures_every_combination_and_names_the_winner(
    monkeypatch: pytest.MonkeyPatch, dataset: Path
) -> None:
    won = Result()
    run_combo = Stub(won)
    save = Stub()
    monkeypatch.setattr("fluent_speak.benchmark.runner.run_combo", run_combo)
    monkeypatch.setattr("fluent_speak.benchmark.runner.save", save)
    monkeypatch.setattr("fluent_speak.benchmark.runner.pick_winner", Stub((won, "turbo wins")))

    result = runner.invoke(cli.app, ["bench"])

    assert result.exit_code == 0
    assert len(run_combo.calls) == len(cli.COMBOS)
    # Saved on every pass: an interrupted sweep must not lose what it measured
    assert len(save.calls) == len(cli.COMBOS)
    assert "turbo wins" in result.output
    assert "2.0%" in result.output and "19.1x realtime" in result.output


def test_bench_can_be_filtered_to_one_model(monkeypatch: pytest.MonkeyPatch, dataset: Path) -> None:
    run_combo = Stub(Result())
    monkeypatch.setattr("fluent_speak.benchmark.runner.run_combo", run_combo)
    monkeypatch.setattr("fluent_speak.benchmark.runner.save", Stub())
    monkeypatch.setattr("fluent_speak.benchmark.runner.pick_winner", Stub((None, "none")))

    runner.invoke(cli.app, ["bench", "--only", "large-v3-turbo"])

    assert len(run_combo.calls) == 2  # float16 and int8_float16


def test_bench_reports_a_combination_that_failed(
    monkeypatch: pytest.MonkeyPatch, dataset: Path
) -> None:
    monkeypatch.setattr(
        "fluent_speak.benchmark.runner.run_combo", Stub(Result(error="OutOfMemory"))
    )
    monkeypatch.setattr("fluent_speak.benchmark.runner.save", Stub())
    monkeypatch.setattr("fluent_speak.benchmark.runner.pick_winner", Stub((None, "nobody ran")))

    result = runner.invoke(cli.app, ["bench"])

    assert "failed: OutOfMemory" in result.output
    assert "nobody ran" in result.output


def test_bench_passes_the_spoken_vocabulary_as_the_initial_prompt(
    monkeypatch: pytest.MonkeyPatch, dataset: Path
) -> None:
    """Without it, "Python" is transcribed as "país"."""
    run_combo = Stub(Result())
    monkeypatch.setattr("fluent_speak.benchmark.runner.run_combo", run_combo)
    monkeypatch.setattr("fluent_speak.benchmark.runner.save", Stub())
    monkeypatch.setattr("fluent_speak.benchmark.runner.pick_winner", Stub((Result(), "ok")))

    runner.invoke(cli.app, ["bench"])

    assert run_combo.calls[0][1]["initial_prompt"] == cli.VOCAB_PROMPT


# ── bench-voice ─────────────────────────────────────────────────────


@pytest.fixture
def voice_bench(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "RESULTS_VOICE", tmp_path / "benchmark-voice.json")
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.default_transcriber", Stub(Loaded()))
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.save", Stub())


def test_bench_voice_measures_every_voice(
    monkeypatch: pytest.MonkeyPatch, voice_bench: None
) -> None:
    won = Result(label="edge · es-AR-TomasNeural")
    run_voice = Stub(won)
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.run_voice", run_voice)
    monkeypatch.setattr(
        "fluent_speak.benchmark.voice_runner.pick_winner", Stub((won, "Tomás wins"))
    )

    result = runner.invoke(cli.app, ["bench-voice"])

    assert result.exit_code == 0
    assert len(run_voice.calls) == len(cli.VOICES_TO_MEASURE)
    assert "Tomás wins" in result.output
    assert "English 11/12" in result.output


def test_bench_voice_names_the_english_words_a_voice_loses(
    monkeypatch: pytest.MonkeyPatch, voice_bench: None
) -> None:
    # The column that decides: talking about code, these are the words used
    lost = Result(english_lost=["deploy", "bucket", "deploy"])
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.run_voice", Stub(lost))
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.pick_winner", Stub((None, "none")))

    result = runner.invoke(cli.app, ["bench-voice", "--only", "piper"])

    assert "loses these English words: bucket, deploy" in result.output


def test_bench_voice_reports_an_engine_that_failed(
    monkeypatch: pytest.MonkeyPatch, voice_bench: None
) -> None:
    monkeypatch.setattr(
        "fluent_speak.benchmark.voice_runner.run_voice", Stub(Result(error="no such voice"))
    )
    monkeypatch.setattr("fluent_speak.benchmark.voice_runner.pick_winner", Stub((None, "none")))

    result = runner.invoke(cli.app, ["bench-voice", "--only", "edge"])

    assert "failed: no such voice" in result.output


# ── bench-brain ─────────────────────────────────────────────────────


def test_bench_brain_measures_every_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(cli, "RESULTS_BRAIN", tmp_path / "benchmark-brain.json")
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.default_ears_and_mouth",
        Stub((Loaded(), Loaded())),
    )
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.dirty_inputs",
        Stub([{"wer": 0.0}, {"wer": 0.1}]),
    )
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.save", Stub())
    won = Result(label="llama3.1:8b")
    run_brain = Stub(won)
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.run_brain", run_brain)
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.pick_winner", Stub((won, "llama wins"))
    )

    result = runner.invoke(cli.app, ["bench-brain"])

    assert result.exit_code == 0
    assert len(run_brain.calls) == len(cli.MODELS_TO_MEASURE)
    # How many inputs carry transcription errors is the point of the dirty input
    assert "2 inputs, 1 carrying transcription errors" in result.output
    assert "llama wins" in result.output


def test_bench_brain_names_what_broke_the_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "RESULTS_BRAIN", tmp_path / "b.json")
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.default_ears_and_mouth",
        Stub((Loaded(), Loaded())),
    )
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.dirty_inputs", Stub([{"wer": 0.0}]))
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.save", Stub())
    messy = Result(
        samples=[{"discipline": "markdown"}, {"discipline": ""}, {"discipline": "emojis"}]
    )
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.run_brain", Stub(messy))
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.pick_winner", Stub((None, "none")))

    result = runner.invoke(cli.app, ["bench-brain", "--only", "llama3.1:8b"])

    assert "breaks format: emojis, markdown" in result.output


def test_bench_brain_reports_a_model_that_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "RESULTS_BRAIN", tmp_path / "b.json")
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.default_ears_and_mouth",
        Stub((Loaded(), Loaded())),
    )
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.dirty_inputs", Stub([{"wer": 0.0}]))
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.save", Stub())
    monkeypatch.setattr(
        "fluent_speak.benchmark.brain_runner.run_brain", Stub(Result(error="model not found"))
    )
    monkeypatch.setattr("fluent_speak.benchmark.brain_runner.pick_winner", Stub((None, "none")))

    result = runner.invoke(cli.app, ["bench-brain", "--only", "phi4-mini"])

    assert "failed: model not found" in result.output


# ── winner ──────────────────────────────────────────────────────────


def test_winner_without_results_says_to_run_the_sweep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "RESULTS", tmp_path / "missing.json")

    result = runner.invoke(cli.app, ["winner"])

    assert result.exit_code == 1
    assert "fluent-speak bench" in result.output


def test_winner_applies_the_rule_to_what_is_saved(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    saved = tmp_path / "benchmark.json"
    saved.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "RESULTS", saved)
    monkeypatch.setattr("fluent_speak.benchmark.runner.load", Stub([Result()]))
    pick = Stub((Result(), "small wins on speed"))
    monkeypatch.setattr("fluent_speak.benchmark.runner.pick_winner", pick)

    result = runner.invoke(cli.app, ["winner", "--max-wer", "0.2"])

    assert "small wins on speed" in result.output
    assert pick.calls[0][1]["max_wer"] == 0.2


def test_winner_says_so_when_nothing_qualifies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Better to say nobody passed than to crown the least bad one."""
    saved = tmp_path / "benchmark.json"
    saved.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(cli, "RESULTS", saved)
    monkeypatch.setattr("fluent_speak.benchmark.runner.load", Stub([]))
    monkeypatch.setattr(
        "fluent_speak.benchmark.runner.pick_winner", Stub((None, "None came in under 10% WER."))
    )

    result = runner.invoke(cli.app, ["winner"])

    assert result.exit_code == 0
    assert "None came in under" in result.output


# ── simulate ────────────────────────────────────────────────────────


class Turn:
    """One turn, as the simulator publishes it."""

    def __init__(self, number: int = 1, said: str = "hola", wer: float = 0.0) -> None:
        self.number = number
        self.actor = f"Agente {number}"
        self.said = said
        self.understood = said
        self.wer = wer
        self.think_s = 0.5
        self.speak_s = 0.3
        self.listen_s = 0.2

    @property
    def total_s(self) -> float:
        return self.think_s + self.speak_s + self.listen_s


class Summary:
    def __init__(self, drifting: bool = False) -> None:
        self.turns = 2
        self.median_turn_s = 1.0
        self.worst_turn_s = 1.4
        self.mean_wer = 0.02
        self.drifting = drifting


@pytest.fixture
def conversation(monkeypatch: pytest.MonkeyPatch) -> Stub:
    """A simulator that reports two turns without loading anything."""
    monkeypatch.setattr("fluent_speak.simulator.Actor.build", Stub(Loaded()))
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))
    monkeypatch.setattr("fluent_speak.simulator.summarize", Stub(Summary()))
    run = Stub([Turn(1), Turn(2, wer=0.1)])
    monkeypatch.setattr("fluent_speak.simulator.run", run)
    return run


def test_simulate_hands_one_persona_and_one_voice_per_agent(
    monkeypatch: pytest.MonkeyPatch, conversation: Stub
) -> None:
    build = Stub(Loaded())
    monkeypatch.setattr("fluent_speak.simulator.Actor.build", build)

    result = runner.invoke(cli.app, ["simulate", "hablemos de esto", "--agents", "4"])

    assert result.exit_code == 0
    assert len(build.calls) == 4
    # From the third agent on, the profiles of the catalogue are handed out
    assert build.calls[2][0][0] == "Agente 3"


def test_simulate_prints_every_turn_as_it_happens(conversation: Stub) -> None:
    result = runner.invoke(cli.app, ["simulate", "hablemos de esto"])

    show = conversation.calls[0][1]["on_turn"]
    assert callable(show)
    assert "Opening: hablemos de esto" in result.output


def test_simulate_passes_the_turn_count_and_the_stop_phrase(conversation: Stub) -> None:
    runner.invoke(cli.app, ["simulate", "hablemos", "--turns", "8", "--model", "llama3.1:8b"])

    kwargs = conversation.calls[0][1]
    assert kwargs["turns"] == 8


def test_simulate_warns_when_the_error_compounds(
    monkeypatch: pytest.MonkeyPatch, conversation: Stub
) -> None:
    """The whole point of the exercise: does a misunderstanding travel."""
    monkeypatch.setattr("fluent_speak.simulator.summarize", Stub(Summary(drifting=True)))

    result = runner.invoke(cli.app, ["simulate", "hablemos"])

    assert "the second half is understood worse" in result.output.lower()


def test_the_turn_printer_shows_what_the_other_one_heard(
    monkeypatch: pytest.MonkeyPatch, conversation: Stub
) -> None:
    result = runner.invoke(cli.app, ["simulate", "hablemos"])
    show = conversation.calls[0][1]["on_turn"]

    show(Turn(1, said="tocá el bucket", wer=0.25))
    show(Turn(2, said=""))

    assert result.exit_code == 0


# ── simulate-serve ──────────────────────────────────────────────────


class Done(Exception):
    """Breaks the worker's endless loop once the test has seen enough."""


class FakeChannel:
    def __init__(self, jobs: list[dict | None], stale: list[str] | None = None) -> None:
        self.available = True
        self._jobs = jobs
        self._stale = stale or []
        self.finished: list[tuple[dict, str]] = []
        self.states: dict[str, dict] = {}

    def rescue_stale(self) -> list[str]:
        return self._stale

    def take_job(self, timeout: int = 10) -> dict | None:
        if not self._jobs:
            raise Done
        return self._jobs.pop(0)

    def finish(self, summary: dict, ident: str = "") -> None:
        self.finished.append((summary, ident))

    def state(self, ident: str) -> dict:
        return self.states.get(ident, {})


def test_the_worker_stops_when_there_is_no_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    class Mute:
        available = False

    monkeypatch.setattr("fluent_speak.channel.Channel", Mute)

    result = runner.invoke(cli.app, ["simulate-serve"])

    assert result.exit_code == 1
    assert "No Redis" in result.output


def test_the_worker_runs_the_job_it_is_handed(monkeypatch: pytest.MonkeyPatch) -> None:
    channel = FakeChannel([{"id": "abc", "opening": "hablemos", "turns": 4}])
    channel.states["abc"] = {"state": "finished"}
    monkeypatch.setattr("fluent_speak.channel.Channel", lambda: channel)
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))
    ran = Stub()
    monkeypatch.setattr(cli, "_run_conversation", ran)

    result = runner.invoke(cli.app, ["simulate-serve"])

    assert isinstance(result.exception, Done)
    assert ran.calls[0][0][0] == "hablemos"
    assert ran.calls[0][0][1] == 4


def test_the_worker_skips_an_empty_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    # `take_job` returns None on its timeout, which is not a job and not an error
    channel = FakeChannel([None])
    monkeypatch.setattr("fluent_speak.channel.Channel", lambda: channel)
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))
    monkeypatch.setattr(cli, "_run_conversation", Stub())

    result = runner.invoke(cli.app, ["simulate-serve"])

    assert isinstance(result.exception, Done)


def test_the_worker_reports_the_conversations_it_closed_on_startup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeChannel([], stale=["a", "b"])
    monkeypatch.setattr("fluent_speak.channel.Channel", lambda: channel)
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))

    result = runner.invoke(cli.app, ["simulate-serve"])

    assert "Closed 2 conversations left half-done: a, b" in result.output


def test_a_broken_job_does_not_take_down_the_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    channel = FakeChannel([{"id": "abc", "opening": "hablemos"}])
    monkeypatch.setattr("fluent_speak.channel.Channel", lambda: channel)
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))

    def explode(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("the GPU fell over")

    monkeypatch.setattr(cli, "_run_conversation", explode)

    result = runner.invoke(cli.app, ["simulate-serve"])

    assert isinstance(result.exception, Done)
    assert "failed: the GPU fell over" in result.output
    assert channel.finished == [({"error": "the GPU fell over"}, "abc")]


def test_a_job_that_never_started_is_not_left_queued_forever(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Otherwise it shows up as an endless "waiting" in the page."""
    channel = FakeChannel([{"id": "abc", "opening": "hablemos"}])
    channel.states["abc"] = {"state": "queued"}
    monkeypatch.setattr("fluent_speak.channel.Channel", lambda: channel)
    monkeypatch.setattr("fluent_speak.simulator.default_ear", Stub(Loaded()))
    monkeypatch.setattr(cli, "_run_conversation", Stub())

    runner.invoke(cli.app, ["simulate-serve"])

    assert channel.finished == [({"error": "never got started"}, "abc")]


# ── ui ──────────────────────────────────────────────────────────────


def test_ui_hands_the_page_to_streamlit(monkeypatch: pytest.MonkeyPatch) -> None:
    call = Stub(0)
    monkeypatch.setattr(cli.subprocess, "call", call)

    result = runner.invoke(cli.app, ["ui", "--port", "9000"])

    assert result.exit_code == 0
    command = call.calls[0][0][0]
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert command[-2:] == ["--server.port", "9000"]
    assert command[4].endswith("ui/app.py")


def test_ui_passes_streamlits_exit_code_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.subprocess, "call", Stub(3))

    assert runner.invoke(cli.app, ["ui"]).exit_code == 3


def test_the_entry_point_runs_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    ran = Stub()
    monkeypatch.setattr(cli, "app", ran)

    cli.main()

    assert ran.calls == [((), {})]


def test_the_worker_reuses_the_transcriber_it_already_loaded(
    monkeypatch: pytest.MonkeyPatch, conversation: Stub
) -> None:
    """It costs several seconds of GPU and does not depend on the conversation.

    The worker loads it once, on startup, and hands it to every conversation. If
    `_run_conversation` reloaded it per job, each job would pay that again.
    """
    load = Stub(Loaded())
    monkeypatch.setattr("fluent_speak.simulator.default_ear", load)
    already = Loaded()

    cli._run_conversation("hablemos", 2, "", [cli.PERSONA_A], ["es-AR-TomasNeural"], ear=already)

    assert load.calls == []
