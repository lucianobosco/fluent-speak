"""The simulator's loop: what travels between two agents, and when it stops.

No models and no Redis. What is under test is the one line the whole exercise
exists for —`heard = turn.understood`, so transcription error accumulates along
the conversation— plus every way the loop is supposed to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from fluent_speak.simulator import (
    Actor,
    Summary,
    Turn,
    _first_sentence,
    _repetition,
    default_ear,
    load,
    run,
    simulate,
    summarize,
)


@dataclass
class Reply:
    text: str
    first_sentence_s: float = 0.4
    tokens_per_s: float = 40.0


@dataclass
class Speech:
    audio: bytes = b"RIFF"
    format: str = "mp3"
    duration_s: float = 1.5


@dataclass
class Transcript:
    text: str


class FakeBrain:
    """Answers from a script, and remembers what it was asked."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.heard: list[str] = []
        self.warm = False

    def warm_up(self) -> None:
        self.warm = True

    async def think(self, text: str) -> Reply:
        self.heard.append(text)
        return Reply(self.replies.pop(0) if self.replies else "algo más")


class FakeVoice:
    def __init__(self) -> None:
        self.said: list[str] = []
        self.warm = False

    def warm_up(self) -> None:
        self.warm = True

    async def say(self, text: str) -> Speech:
        self.said.append(text)
        return Speech()


class MishearingEar:
    """Hears something other than what was said, which is the point."""

    def __init__(self, *heard: str) -> None:
        self.heard = list(heard)

    async def transcribe(self, audio: bytes) -> Transcript:
        return Transcript(self.heard.pop(0) if self.heard else "lo que sea")


class SilentChannel:
    """Accepts everything and blocks nothing. Records what it was published."""

    def __init__(
        self,
        stop_after: int | None = None,
        deleted_after: int | None = None,
        stop_on_call: int | None = None,
    ) -> None:
        self.published: list[dict[str, Any]] = []
        self.finished: list[dict[str, Any]] = []
        self.beats = 0
        self.stop_calls = 0
        self._stop_after = stop_after
        self._deleted_after = deleted_after
        self._stop_on_call = stop_on_call

    def start(self, meta: dict[str, Any]) -> str:
        self.meta = meta
        return meta.get("id") or "conv-1"

    def beat(self) -> None:
        self.beats += 1

    def should_stop(self) -> bool:
        # `stop_on_call` targets the second check of a turn: the loop asks once
        # before thinking and again after the reply, and stopping in between is
        # what saves paying for the speaking half on the way out.
        self.stop_calls += 1
        if self._stop_on_call is not None:
            return self.stop_calls >= self._stop_on_call
        return self._stop_after is not None and self.beats > self._stop_after

    def deleted(self, ident: str | None = None) -> bool:
        return self._deleted_after is not None and self.beats > self._deleted_after

    def publish(self, turn: dict[str, Any], ident: str | None = None) -> None:
        self.published.append(turn)

    def finish(self, summary: dict[str, Any], ident: str | None = None) -> None:
        self.finished.append(summary)

    def turns(self, since: int = 0, ident: str | None = None) -> list[dict[str, Any]]:
        return self.published[since:]


def _actor(name: str, *replies: str) -> Actor:
    return Actor(name=name, brain=FakeBrain(*replies), voice=FakeVoice(), persona="Sos alguien.")


# ── What travels between them ───────────────────────────────────────


async def test_what_the_next_one_hears_is_what_was_understood() -> None:
    """The whole exercise. If this ever passes `said`, the point is lost.

    The audio one agent produces goes into the other one's ear, so what arrives
    is the transcription — errors and all — and those errors enter its history.
    """
    a, b = _actor("Agente 1", "tocá el bucket"), _actor("Agente 2", "tocá el bucket")
    channel = SilentChannel()

    turns = await simulate(
        [a, b],
        MishearingEar("tocá el basquet", "tocá el basquet"),
        opening="hablemos de esto",
        turns=2,
        channel=channel,
    )

    assert turns[0].said == "tocá el bucket"
    assert turns[0].understood == "tocá el basquet"
    # And the mishearing, not the original, is what the next one was handed
    assert turns[1].heard == turns[0].understood


async def test_the_first_one_is_handed_the_opening_line() -> None:
    a = _actor("Agente 1", "bueno")
    turns = await simulate(
        [a], MishearingEar("bueno"), opening="arranquemos", turns=1, channel=SilentChannel()
    )

    assert a.brain.heard[0] == "arranquemos"
    assert turns[0].heard == "arranquemos"


async def test_a_turn_carries_what_it_cost_and_what_was_lost() -> None:
    turns = await simulate(
        [_actor("Agente 1", "tocá el bucket")],
        MishearingEar("tocá el basquet"),
        opening="dale",
        turns=1,
        channel=SilentChannel(),
    )

    turn = turns[0]
    assert turn.wer > 0  # one word in three came back wrong
    assert turn.audio_b64 and turn.audio_format == "mp3"
    assert turn.audio_s == 1.5
    assert turn.total_s == turn.think_s + turn.speak_s + turn.listen_s


async def test_a_single_agent_answers_itself() -> None:
    a = _actor("Agente 1", "una", "dos")
    turns = await simulate(
        [a], MishearingEar("una", "dos"), opening="empezá", turns=2, channel=SilentChannel()
    )

    assert [t.actor for t in turns] == ["Agente 1", "Agente 1"]


async def test_every_agent_speaks_once_per_round() -> None:
    """A shuffled round, not a fixed rotation, and nobody twice in a row.

    Going always in the same order teaches each agent who it is answering and the
    conversation settles into a rhythm that is the order talking, not the topic.
    """
    actors = [_actor(f"Agente {i}", *["algo"] * 4) for i in range(1, 5)]

    turns = await simulate(
        actors, MishearingEar(), opening="dale", turns=8, channel=SilentChannel()
    )

    first_round = {t.actor for t in turns[:4]}
    assert first_round == {a.name for a in actors}
    assert all(turns[i].actor != turns[i + 1].actor for i in range(len(turns) - 1))


# ── How it stops ────────────────────────────────────────────────────


async def test_it_stops_at_the_turn_count() -> None:
    turns = await simulate(
        [_actor("Agente 1", *["algo"] * 9)],
        MishearingEar(),
        opening="dale",
        turns=3,
        channel=SilentChannel(),
    )
    assert len(turns) == 3


async def test_zero_turns_means_no_limit_and_something_else_has_to_stop_it() -> None:
    channel = SilentChannel(stop_after=4)

    turns = await simulate(
        [_actor("Agente 1", *["algo"] * 20)],
        MishearingEar(),
        opening="dale",
        turns=0,
        channel=channel,
    )

    assert 0 < len(turns) <= 5


async def test_a_model_that_answers_nothing_ends_the_conversation() -> None:
    # Recorded rather than dropped: an empty turn is the explanation of why the
    # conversation is short
    turns = await simulate(
        [_actor("Agente 1", "algo", "")],
        MishearingEar(),
        opening="dale",
        turns=5,
        channel=SilentChannel(),
    )

    assert len(turns) == 2 and turns[-1].said == ""


async def test_a_deleted_conversation_stops_the_loop() -> None:
    """Refusing to write is not the same as stopping.

    Deleting one while it ran left the loop thinking and speaking into the void,
    holding the GPU and leaving the next job queued behind it.
    """
    channel = SilentChannel(deleted_after=2)

    turns = await simulate(
        [_actor("Agente 1", *["algo"] * 10)],
        MishearingEar(),
        opening="dale",
        turns=10,
        channel=channel,
    )

    assert len(turns) < 10


async def test_it_stops_when_they_reach_what_they_were_asked_for() -> None:
    turns = await simulate(
        [_actor("Agente 1", "IDEA ELEGIDA: monitoreo remoto de equipos médicos", "sigo")],
        MishearingEar("IDEA ELEGIDA: monitoreo remoto de equipos médicos"),
        opening="elijan una",
        turns=5,
        channel=SilentChannel(),
        stop_phrase="IDEA ELEGIDA",
    )

    assert len(turns) == 1


async def test_stopping_between_thinking_and_speaking_costs_no_audio() -> None:
    # Checked again after the reply and before synthesising: speaking is the
    # expensive half, and there is no point paying for it on the way out
    channel = SilentChannel(stop_after=0)

    turns = await simulate(
        [_actor("Agente 1", "algo")],
        MishearingEar(),
        opening="dale",
        turns=3,
        channel=channel,
    )

    assert turns == []


async def test_stopping_after_the_reply_costs_no_synthesis() -> None:
    """Speaking is the expensive half; there is no point paying for it on the way out.

    The loop checks again between thinking and speaking, so a stop requested
    while the model was still writing takes effect without synthesising the reply
    or transcribing it back.
    """
    a = _actor("Agente 1", "una respuesta entera")
    channel = SilentChannel(stop_on_call=2)

    turns = await simulate([a], MishearingEar(), opening="dale", turns=3, channel=channel)

    assert turns == []
    assert a.brain.heard == ["dale"]  # it did think
    assert a.voice.said == []  # and it never spoke


async def test_a_conversation_with_no_agents_is_refused() -> None:
    with pytest.raises(ValueError, match="at least one actor"):
        await simulate([], MishearingEar(), opening="dale", turns=1, channel=SilentChannel())


# ── The nudge ───────────────────────────────────────────────────────


async def test_the_nudge_reaches_the_speaker_and_is_never_spoken() -> None:
    """It travels with what the speaker receives, not with what it says."""
    a = _actor("Agente 1", *["algo"] * 4)

    turns = await simulate(
        [a],
        MishearingEar(),
        opening="dale",
        turns=4,
        channel=SilentChannel(),
        nudge_every=2,
    )

    nudged = [h for h in a.brain.heard if "acordate de lo tuyo" in h]
    assert nudged, a.brain.heard
    # Nobody pronounces it: it is in neither what was said nor what was heard
    assert all("acordate" not in t.said for t in turns)
    assert all("acordate" not in t.heard for t in turns)


async def test_the_nudge_quotes_the_role_back() -> None:
    # Measured: by turn five everyone agrees with everyone and the one meant to
    # validate is proposing ideas. The system prompt says it once, at the start
    a = Actor(
        name="Agente 1",
        brain=FakeBrain(*["algo"] * 4),
        voice=FakeVoice(),
        persona="Convertís cada idea en el experimento más barato. Pedís la prueba.",
    )

    await simulate(
        [a], MishearingEar(), opening="dale", turns=4, channel=SilentChannel(), nudge_every=2
    )

    assert any("Convertís cada idea" in h for h in a.brain.heard)


async def test_the_nudge_can_be_turned_off() -> None:
    a = _actor("Agente 1", *["algo"] * 4)

    await simulate(
        [a], MishearingEar(), opening="dale", turns=4, channel=SilentChannel(), nudge_every=0
    )

    assert not any("acordate" in h for h in a.brain.heard)


def test_the_role_is_quoted_as_one_line() -> None:
    persona = "Sos quien lo tendría que construir. Por cada idea decís qué hace falta."
    assert _first_sentence(persona) == "Sos quien lo tendría que construir."


def test_a_role_with_no_full_stop_is_cut_to_length() -> None:
    assert len(_first_sentence("x" * 400)) == 180


def test_a_role_written_across_lines_becomes_one() -> None:
    assert "\n" not in _first_sentence("Sos alguien\nque pregunta: mucho")


# ── Publishing and reading back ─────────────────────────────────────


async def test_every_turn_is_published_as_it_happens() -> None:
    # Not at the end: the page shows the conversation while it is still going
    channel = SilentChannel()

    await simulate(
        [_actor("Agente 1", "una", "dos")],
        MishearingEar(),
        opening="dale",
        turns=2,
        channel=channel,
    )

    assert len(channel.published) == 2
    assert channel.finished and channel.finished[0]["turns"] == 2


async def test_the_callback_sees_each_turn_too() -> None:
    seen: list[Turn] = []

    await simulate(
        [_actor("Agente 1", "una")],
        MishearingEar(),
        opening="dale",
        turns=1,
        channel=SilentChannel(),
        on_turn=seen.append,
    )

    assert [t.number for t in seen] == [1]


async def test_the_stored_meta_still_names_the_first_two() -> None:
    # Written for the conversations already stored, and for whoever reads only
    # the first two
    channel = SilentChannel()

    await simulate(
        [_actor("Agente 1", "una"), _actor("Agente 2", "dos")],
        MishearingEar(),
        opening="dale",
        turns=2,
        channel=channel,
        ident="mio",
    )

    assert channel.meta["a"] == "Agente 1" and channel.meta["b"] == "Agente 2"
    assert channel.meta["actors"] == ["Agente 1", "Agente 2"]
    assert channel.meta["id"] == "mio"


def test_turns_can_be_read_back_from_the_channel() -> None:
    channel = SilentChannel()
    channel.published.append(
        {"number": 1, "actor": "Agente 1", "heard": "a", "said": "b", "understood": "c"}
    )

    read = load(channel)

    assert read == [Turn(number=1, actor="Agente 1", heard="a", said="b", understood="c")]


def test_reading_back_with_no_channel_given_builds_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fluent_speak.channel._client", lambda: None)
    assert load() == []


async def test_a_conversation_with_no_channel_given_builds_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no Redis it all degrades into doing nothing, and still runs."""
    monkeypatch.setattr("fluent_speak.channel._client", lambda: None)

    turns = await simulate([_actor("Agente 1", "una")], MishearingEar(), opening="dale", turns=1)

    assert len(turns) == 1


# ── The summary ─────────────────────────────────────────────────────


def test_a_conversation_that_never_spoke_summarises_to_nothing() -> None:
    assert summarize([]) == Summary()
    assert summarize([Turn(number=1, actor="a", heard="", said="   ", understood="")]) == Summary()


def test_the_summary_reports_the_typical_turn_and_the_worst() -> None:
    turns = [
        Turn(number=1, actor="a", heard="", said="uno", understood="uno", think_s=1.0, wer=0.0),
        Turn(number=2, actor="b", heard="", said="dos", understood="dos", think_s=3.0, wer=0.2),
        Turn(number=3, actor="a", heard="", said="tres", understood="tres", think_s=2.0, wer=0.1),
    ]

    summary = summarize(turns)

    assert summary.turns == 3
    assert summary.median_turn_s == 2.0
    assert summary.worst_turn_s == 3.0
    assert summary.mean_wer == pytest.approx(0.1)
    assert summary.drift == [0.0, 0.2, 0.1]


def test_drift_needs_enough_turns_to_mean_anything() -> None:
    # A hint, not a statistical test: with three turns there is no room for one
    assert not Summary(drift=[0.0, 0.5, 0.9]).drifting


def test_drift_shows_when_the_second_half_is_understood_worse() -> None:
    assert Summary(drift=[0.0, 0.0, 0.4, 0.5]).drifting


def test_a_steady_conversation_does_not_drift() -> None:
    assert not Summary(drift=[0.1, 0.1, 0.1, 0.1]).drifting


def test_repetition_of_a_single_turn_is_nothing() -> None:
    assert _repetition(["una sola cosa"]) == 0.0


def test_two_agents_paraphrasing_each_other_scores_high() -> None:
    """The wear of a long conversation, as a number instead of an impression."""
    same = ["Hay que ver quién paga esto primero"] * 4
    assert _repetition(same) > 0.9


def test_turns_that_say_different_things_score_low() -> None:
    different = [
        "Quién paga esto y cuánto",
        "El índice compuesto no sirve acá",
        "Probaría con una semana de datos",
    ]
    assert _repetition(different) < 0.5


# ── Building an actor ───────────────────────────────────────────────


def test_an_actor_gets_its_own_prompt_with_the_topic_in_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An actor in a two-way conversation is nobody's helper.

    Inheriting the assistant framing made it treat the other one as if it had
    asked for something, and the opening had to reach it as the topic: as a plain
    first message it only reached the first agent.
    """
    built: list[Any] = []

    class Brain:
        def __init__(self, config: Any) -> None:
            built.append(config)

    monkeypatch.setattr("fluent_speak.simulator.Brain", Brain)
    monkeypatch.setattr("fluent_speak.simulator.Voice", lambda config: config)

    actor = Actor.build(
        "Agente 1", "Sos el que valida.", "es-AR-TomasNeural", topic="qué construir"
    )

    config = built[0]
    assert "Sos el que valida." in config.system_prompt
    assert "«qué construir»" in config.system_prompt
    # They remember more than in the assistant case: with eight exchanges they do
    # not notice they are repeating what they said a while ago
    assert config.history_turns >= 16
    assert actor.persona == "Sos el que valida."


def test_an_actor_can_be_pinned_to_a_model(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Any] = []
    monkeypatch.setattr("fluent_speak.simulator.Brain", lambda config: built.append(config))
    monkeypatch.setattr("fluent_speak.simulator.Voice", lambda config: config)

    Actor.build("Agente 1", "Sos alguien.", "es-AR-TomasNeural", "qwen3:8b")

    assert built[0].model == "qwen3:8b"


def test_warming_an_actor_warms_both_halves() -> None:
    actor = _actor("Agente 1")
    actor.warm_up()
    assert actor.brain.warm and actor.voice.warm


def test_the_shared_ear_is_the_configured_transcriber() -> None:
    ear = default_ear()
    assert ear.config.model


# ── The synchronous wrapper ─────────────────────────────────────────


def test_the_wrapper_runs_a_conversation_to_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the CLI calls: the same loop, without an event loop of its own."""
    monkeypatch.setattr("fluent_speak.channel._client", lambda: None)
    turns = run(
        [_actor("Agente 1", "una", "dos")],
        MishearingEar(),
        opening="dale",
        turns=2,
    )

    assert [t.number for t in turns] == [1, 2]


async def test_a_new_round_never_opens_with_whoever_just_spoke(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shuffle can deal the previous speaker first; the swap undoes that.

    Everyone still speaks once per round, so nobody is starved — but two turns in
    a row would have an agent answering itself, which is the one thing the
    rotation exists to prevent. The shuffle is replaced here by an alternating
    one, because leaving this to chance would make the test flaky rather than
    deterministic.
    """
    orders = [[0, 1], [1, 0]]

    def deal(items: list[int]) -> None:
        items[:] = orders[min(len(orders) - 1, deal.calls)]
        deal.calls += 1

    deal.calls = 0
    monkeypatch.setattr("fluent_speak.simulator.random.shuffle", deal)

    actors = [_actor("Agente 1", *["algo"] * 3), _actor("Agente 2", *["algo"] * 3)]

    turns = await simulate(
        actors, MishearingEar(), opening="dale", turns=4, channel=SilentChannel()
    )

    spoke = [t.actor for t in turns]
    assert spoke == ["Agente 1", "Agente 2", "Agente 1", "Agente 2"]
    assert all(spoke[i] != spoke[i + 1] for i in range(len(spoke) - 1))
