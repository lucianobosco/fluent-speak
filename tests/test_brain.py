"""Box 4 tests. No GPU, no network and no models: the engine is a double."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from fluent_speak.benchmark.brain_runner import BrainResult, pick_winner
from fluent_speak.brain import (
    Brain,
    BrainConfig,
    Message,
    has_emoji,
    has_markdown,
    is_speakable,
    looks_spanish,
    sentence_buffer,
    split_sentences,
)
from fluent_speak.brain.diagnostics import Attempt, Diagnostics


class FakeEngine:
    """Fake engine: emits fixed chunks and remembers what it was asked for."""

    name = "fake"

    def __init__(self, chunks: list[str] | None = None, error: Exception | None = None) -> None:
        self.chunks = chunks if chunks is not None else ["Hola. ", "¿Cómo va?"]
        self.error = error
        self.recibido: list[Message] = []
        self.loaded = False

    def stream(self, messages: list[Message]) -> Iterator[str]:
        self.recibido = list(messages)
        if self.error:
            raise self.error
        yield from self.chunks

    def load(self) -> None:
        self.loaded = True

    def list_models(self) -> list[str]:
        return ["fake:1b"]


# ── Splitting into sentences ────────────────────────────────────────


def test_split_sentences_breaks_on_punctuation() -> None:
    assert split_sentences("Uno. Dos! ¿Tres?") == ["Uno.", "Dos!", "¿Tres?"]


def test_split_sentences_does_not_break_on_decimals() -> None:
    assert split_sentences("Tarda 2.5 segundos.") == ["Tarda 2.5 segundos."]


def test_split_sentences_does_not_break_on_abbreviations() -> None:
    assert split_sentences("Mirá el ticket, etc. Después vemos.") == [
        "Mirá el ticket, etc. Después vemos."
    ]


def test_split_sentences_returns_the_unpunctuated_tail() -> None:
    assert split_sentences("Frase entera. A medio escribir") == [
        "Frase entera.",
        "A medio escribir",
    ]


def test_sentence_buffer_emits_as_soon_as_a_sentence_is_complete() -> None:
    feed = sentence_buffer()
    assert feed("Hola") == []
    assert feed(", ¿cómo") == []
    # The sentence comes out in the chunk that closes it, not at the end of the stream
    assert feed(" va? Todo") == ["Hola, ¿cómo va?"]
    assert feed(None) == ["Todo"]


def test_closing_the_buffer_with_nothing_pending_returns_nothing() -> None:
    feed = sentence_buffer()
    assert feed("Listo.") == ["Listo."]
    assert feed(None) == []


# ── Whether it can be spoken ────────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "```python\nprint()\n```",
        "- primero\n- segundo",
        "1. primero\n2. segundo",
        "## Título",
        "Esto es **importante**",
        "Usá `git rebase`",
        "Mirá [la doc](http://x.com)",
    ],
)
def test_has_markdown_catches_what_cannot_be_spoken(text) -> None:
    assert has_markdown(text)


def test_has_markdown_is_not_fooled_by_plain_text() -> None:
    assert not has_markdown("Mirá el ticket del backlog, creo que está mal estimado.")


def test_has_emoji() -> None:
    assert has_emoji("Listo 🚀")
    assert not has_emoji("Listo, quedó andando.")


def test_looks_spanish_tells_spanish_from_english() -> None:
    assert looks_spanish("Fijate que el deploy no levantó por una variable.")
    assert not looks_spanish("You would have to check the logs and the config with that.")


def test_is_speakable_accepts_a_normal_reply() -> None:
    ok, reasons = is_speakable("Mirá los logs del deploy. Ahí suele estar la pista.")
    assert ok and reasons == []


def test_is_speakable_collects_every_reason() -> None:
    ok, reasons = is_speakable("- uno\n- dos 🚀")
    assert not ok
    assert "markdown" in reasons and "emojis" in reasons


def test_is_speakable_rejects_empty_text() -> None:
    # A model that spent its whole budget on reasoning returns this
    ok, reasons = is_speakable("   ")
    assert not ok and reasons == ["empty"]


def test_is_speakable_rejects_an_overlong_reply() -> None:
    ok, reasons = is_speakable("Una. Dos. Tres. Cuatro.")
    assert not ok and "too long" in reasons


# ── The box ─────────────────────────────────────────────────────────


async def test_think_returns_the_whole_reply() -> None:
    brain = Brain(BrainConfig(), engine=FakeEngine(["Todo ", "bien."]))
    reply = await brain.think("¿cómo va?")
    assert reply.text == "Todo bien."


async def test_think_with_empty_text_does_not_call_the_engine() -> None:
    engine = FakeEngine()
    brain = Brain(BrainConfig(), engine=engine)
    reply = await brain.think("   ")
    assert reply.empty
    assert engine.recibido == []


async def test_the_system_prompt_always_comes_first() -> None:
    engine = FakeEngine()
    brain = Brain(BrainConfig(system_prompt="sé breve"), engine=engine)
    await brain.think("hola")
    assert engine.recibido[0] == Message("system", "sé breve")
    assert engine.recibido[-1] == Message("user", "hola")


async def test_it_remembers_the_previous_turns() -> None:
    engine = FakeEngine(["ajá."])
    brain = Brain(BrainConfig(), engine=engine)
    await brain.think("primero")
    await brain.think("segundo")
    # The first message is the system prompt; behind it, the old turn and the new one
    assert [m.content for m in engine.recibido[1:]] == ["primero", "ajá.", "segundo"]


async def test_history_is_trimmed_from_the_oldest() -> None:
    engine = FakeEngine(["ok."])
    brain = Brain(BrainConfig(history_turns=2), engine=engine)
    for i in range(5):
        await brain.think(f"turno {i}")
    # Two exchanges = four messages, and they are the most recent ones
    assert len(brain.history) == 4
    assert brain.history[0].content == "turno 3"


async def test_trimming_never_drops_the_system_prompt() -> None:
    engine = FakeEngine(["ok."])
    brain = Brain(BrainConfig(history_turns=1, system_prompt="sé breve"), engine=engine)
    for i in range(4):
        await brain.think(f"turno {i}")
    assert engine.recibido[0] == Message("system", "sé breve")


async def test_forget_clears_the_history_and_keeps_the_config() -> None:
    brain = Brain(BrainConfig(model="x"), engine=FakeEngine())
    await brain.think("hola")
    brain.forget()
    assert brain.history == []
    assert brain.config.model == "x"


async def test_think_aloud_emits_whole_sentences() -> None:
    engine = FakeEngine(["Mirá los logs. ", "Ahí está la ", "pista."])
    brain = Brain(BrainConfig(), engine=engine)
    phrases = [f async for f in brain.think_aloud("no anda")]
    assert phrases == ["Mirá los logs.", "Ahí está la pista."]


async def test_think_aloud_also_remembers_the_turn() -> None:
    brain = Brain(BrainConfig(), engine=FakeEngine(["Listo."]))
    _ = [f async for f in brain.think_aloud("dale")]
    assert [m.content for m in brain.history] == ["dale", "Listo."]


async def test_a_failing_engine_is_recorded_and_reraised() -> None:
    brain = Brain(BrainConfig(), engine=FakeEngine(error=RuntimeError("sin GPU")))
    with pytest.raises(RuntimeError):
        await brain.think("hola")
    assert brain.diagnostics.failed == 1


async def test_warm_up_loads_the_engine() -> None:
    engine = FakeEngine()
    Brain(BrainConfig(), engine=engine).warm_up()
    assert engine.loaded


# ── Diagnostics ─────────────────────────────────────────────────────


def test_median_ignores_one_slow_turn() -> None:
    d = Diagnostics()
    for t in (0.4, 0.5, 0.6, 30.0):  # the last one is the model loading
        d.record(Attempt(10, 20, t, t))
    assert d.median_first_sentence_s == pytest.approx(0.55)
    assert d.worst_first_sentence_s == 30.0


def test_failed_turns_do_not_count_towards_the_timings() -> None:
    d = Diagnostics()
    d.record(Attempt(10, 20, 0.5, 0.5))
    d.record(Attempt(10, 0, 0.0, 0.0, error="se cayó"))
    assert d.median_first_sentence_s == 0.5
    assert d.failed == 1


def test_reset_zeroes_the_diagnostics() -> None:
    d = Diagnostics()
    d.record(Attempt(10, 20, 0.5, 0.5, tokens=7))
    d.reset()
    assert d.total == 0 and d.total_tokens == 0 and not d.history


# ── The decision rule ───────────────────────────────────────────────


def _resultado(name, *, s=0.5, disc=1.0, wer=0.0, vram=1000):
    return BrainResult(
        model=name,
        first_sentence_median_s=s,
        discipline=disc,
        speakable_wer=wer,
        vram_mb=vram,
        turns=8,
    )


def test_the_fastest_among_those_passing_the_filters_wins() -> None:
    winner, _ = pick_winner([_resultado("lento", s=0.9), _resultado("rapido", s=0.4)])
    assert winner.model == "rapido"


def test_on_an_equal_wait_the_one_using_less_vram_wins() -> None:
    winner, _ = pick_winner(
        [_resultado("grande", s=0.5, vram=9000), _resultado("chico", s=0.5, vram=3000)]
    )
    assert winner.model == "chico"


def test_a_model_that_takes_too_long_is_discarded_even_if_disciplined() -> None:
    winner, reason = pick_winner([_resultado("lento", s=2.0)])
    assert winner is None and "2.00s" in reason


def test_an_undisciplined_model_is_discarded_even_if_it_is_the_fastest() -> None:
    winner, _ = pick_winner([_resultado("suelto", s=0.1, disc=0.5), _resultado("formal", s=0.8)])
    assert winner.model == "formal"


def test_a_model_that_cannot_be_spoken_is_discarded() -> None:
    winner, _ = pick_winner([_resultado("ilegible", s=0.1, wer=0.30), _resultado("claro", s=0.8)])
    assert winner.model == "claro"


def test_when_nobody_qualifies_it_says_how_each_one_failed() -> None:
    winner, reason = pick_winner([_resultado("a", s=3.0), _resultado("b", disc=0.2)])
    assert winner is None
    assert "a (3.00s)" in reason and "20% discipline" in reason


def test_models_that_failed_never_sneak_in_as_winners() -> None:
    roto = BrainResult(model="roto", error="ConnectError", turns=0)
    winner, _ = pick_winner([roto, _resultado("bueno")])
    assert winner.model == "bueno"


def test_without_a_single_measurement_there_is_no_winner() -> None:
    winner, reason = pick_winner([])
    assert winner is None and "No model managed to run" in reason


# ── Configuration ───────────────────────────────────────────────────


def test_config_ignores_unknown_keys() -> None:
    c = BrainConfig.from_dict({"model": "x", "inventada": 1})
    assert c.model == "x"


def test_a_missing_config_file_falls_back_to_the_defaults() -> None:
    assert BrainConfig.load("no/existe.toml").engine == "ollama"


def test_the_environment_variable_wins_over_the_file(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://other:1234")
    assert BrainConfig(host="http://ollama:11434").host == "http://other:1234"
