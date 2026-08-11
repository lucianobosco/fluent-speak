"""Channel tests. No Redis: a fake with the handful of commands it uses."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from fluent_speak.channel import (
    KEY_CURRENT,
    KEY_HEARTBEAT,
    KEY_INDEX,
    KEY_STOP,
    QUEUE_GRACE_S,
    RECENT_AUDIO,
    Channel,
    _client,
    _new_id,
    _state_key,
    _turns_key,
    host,
)


class FakeRedis:
    """Enough Redis to exercise the channel: lists and plain keys.

    Deliberately not a mock. The channel's job is bookkeeping across several keys
    at once —an index, a state blob, a list of turns— and a mock that records
    calls would assert that the calls happened rather than that the bookkeeping
    came out right, which is where every real bug here has been.
    """

    def __init__(self) -> None:
        self.lists: dict[str, list[str]] = {}
        self.keys: dict[str, Any] = {}

    # ── lists ────────────────────────────────────────────────────────
    def lrange(self, key: str, start: int, end: int) -> list[str]:
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def lrem(self, key: str, count: int, value: str) -> None:
        if value in self.lists.get(key, []):
            self.lists[key].remove(value)

    def lpos(self, key: str, value: str) -> int | None:
        items = self.lists.get(key, [])
        return items.index(value) if value in items else None

    def llen(self, key: str) -> int:
        return len(self.lists.get(key, []))

    def rpush(self, key: str, value: str) -> None:
        self.lists.setdefault(key, []).append(value)

    def lpush(self, key: str, value: str) -> None:
        self.lists.setdefault(key, []).insert(0, value)

    def lindex(self, key: str, index: int) -> str | None:
        items = self.lists.get(key, [])
        return items[index] if -len(items) <= index < len(items) else None

    def lset(self, key: str, index: int, value: str) -> None:
        self.lists[key][index] = value

    def blpop(self, key: str, timeout: int = 0) -> tuple[str, str] | None:
        items = self.lists.get(key, [])
        return (key, items.pop(0)) if items else None

    # ── keys ─────────────────────────────────────────────────────────
    def get(self, key: str) -> Any:
        return self.keys.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> None:
        self.keys[key] = value

    def delete(self, *keys: str) -> None:
        for k in keys:
            self.keys.pop(k, None)
            self.lists.pop(k, None)

    def expire(self, key: str, ttl: int) -> None:
        pass

    def scan_iter(self, match: str) -> list[str]:
        prefix = match.rstrip("*")
        return [k for k in (*self.keys, *self.lists) if k.startswith(prefix)]


def _with(*convs: dict) -> Channel:
    """A channel holding the given conversations, and nobody running them."""
    client = FakeRedis()
    for conv in convs:
        client.lists.setdefault(KEY_INDEX, []).append(conv["id"])
        client.keys[_state_key(conv["id"])] = json.dumps(conv)
    return Channel(client)


@pytest.fixture
def mute(monkeypatch: pytest.MonkeyPatch) -> Channel:
    """A channel with no Redis at all, whatever the machine is running."""
    monkeypatch.setattr("fluent_speak.channel._client", lambda: None)
    return Channel()


# ── Deleted while running ───────────────────────────────────────────


def test_a_listed_conversation_is_not_deleted() -> None:
    assert not _with({"id": "abc", "state": "running"}).deleted("abc")


def test_one_removed_from_the_index_counts_as_deleted() -> None:
    # This is what "delete all" does while the simulator is still running it
    assert _with({"id": "abc", "state": "running"}).deleted("otra")


def test_with_no_conversation_at_all_nothing_was_deleted() -> None:
    # `deleted()` falls back to `current()`, and with nothing current there is
    # nothing to have been deleted — it must not report the absence as a deletion
    assert not _with().deleted()


def test_without_redis_nothing_was_deleted(mute: Channel) -> None:
    # With no channel there is no list to be removed from: the loop has to go on
    assert not mute.available
    assert not mute.deleted("abc")


# ── Rescuing the stale ones ─────────────────────────────────────────


def test_a_running_one_with_no_heartbeat_is_rescued() -> None:
    c = _with({"id": "abc", "state": "running"})
    assert c.rescue_stale() == ["abc"]
    assert c.state("abc")["state"] == "finished"


def test_a_just_queued_one_is_left_alone() -> None:
    # The bug that made starting look broken: between requesting it and the
    # simulator picking it up there is no heartbeat, and the page rescued the
    # conversation it had just started
    c = _with({"id": "abc", "state": "queued", "queued_at": time.time()})
    assert c.rescue_stale() == []
    assert c.state("abc")["state"] == "queued"


def test_one_queued_with_nobody_to_pick_it_up_is_rescued_in_the_end() -> None:
    c = _with({"id": "abc", "state": "queued", "queued_at": time.time() - QUEUE_GRACE_S - 1})
    assert c.rescue_stale() == ["abc"]


def test_a_queued_one_with_no_timestamp_is_rescued() -> None:
    # Written before `queued_at` existed, or by hand. Treated as long overdue
    # rather than as brand new, or it would block every future conversation
    assert _with({"id": "abc", "state": "queued"}).rescue_stale() == ["abc"]


def test_a_finished_one_is_not_rescued_again() -> None:
    assert _with({"id": "abc", "state": "finished"}).rescue_stale() == []


def test_with_a_live_simulator_nothing_is_rescued() -> None:
    c = _with({"id": "abc", "state": "running"})
    c._redis.keys[KEY_HEARTBEAT] = "1"
    assert c.rescue_stale() == []


def test_without_redis_there_is_nothing_to_rescue(mute: Channel) -> None:
    assert mute.rescue_stale() == []


# ── Starting, publishing, finishing ─────────────────────────────────


def test_starting_keeps_what_the_job_was_requested_with() -> None:
    # The simulator only knows the four things it needs to run; the nudge, the
    # closing phrase and the profiles come from the request and must survive
    c = _with()
    c.request({"opening": "hola", "turns": 0, "nudge": 10, "stop_phrase": "IDEA ELEGIDA"})
    ident = c.current()
    assert ident
    c.start({"id": ident, "a": "Agente 1", "b": "Agente 2", "turns": 0, "opening": "hola"})
    state = c.state(ident)
    assert state["state"] == "running"
    assert state["nudge"] == 10 and state["stop_phrase"] == "IDEA ELEGIDA"


def test_starting_without_an_id_invents_one() -> None:
    c = _with()
    ident = c.start({"opening": "hola"})
    assert ident and c.state(ident)["state"] == "running"


def test_registering_twice_leaves_one_entry() -> None:
    # A conversation queued from the UI is registered when requested and again
    # when it starts; without the lrem it appeared twice in the list
    c = _with()
    c.request({"opening": "hola"})
    ident = c.current()
    assert ident
    c.start({"id": ident, "opening": "hola"})
    assert c._redis.lists[KEY_INDEX].count(ident) == 1


def test_without_redis_starting_still_answers_an_id(mute: Channel) -> None:
    # The simulator has to run from a terminal on a machine with no Redis
    assert mute.start({"id": "abc"}) == "abc"


def test_a_published_turn_can_be_read_back() -> None:
    c = _with({"id": "abc", "state": "running"})
    c.publish({"number": 1, "said": "hola"}, "abc")
    assert c.turns(ident="abc") == [{"number": 1, "said": "hola"}]
    assert c.count("abc") == 1


def test_turns_can_be_asked_for_from_a_point_on() -> None:
    # What the page does on every refresh: pulling all of them meant moving the
    # whole audio every couple of seconds
    c = _with({"id": "abc", "state": "running"})
    for n in (1, 2, 3):
        c.publish({"number": n}, "abc")
    assert c.turns(since=2, ident="abc") == [{"number": 3}]


def test_publishing_to_a_deleted_conversation_writes_nothing() -> None:
    # Refusing to write is what stops a deleted conversation leaving a zombie
    # outside the index — invisible in the list and taking up Redis all the same
    c = _with({"id": "abc", "state": "running"})
    c.delete("abc")
    c.publish({"number": 1}, "abc")
    assert c.turns(ident="abc") == []


def test_publishing_with_nothing_current_writes_nothing() -> None:
    assert _with().publish({"number": 1}) is None


def test_without_redis_publishing_is_a_no_op(mute: Channel) -> None:
    assert mute.publish({"number": 1}) is None
    assert mute.turns() == []
    assert mute.count() == 0
    assert mute.state() == {}


def test_the_audio_of_old_turns_is_dropped() -> None:
    """Text is kept in full; audio is 60 KB a turn and would fill Redis."""
    c = _with({"id": "abc", "state": "running"})
    for n in range(RECENT_AUDIO + 2):
        c.publish({"number": n, "audio_b64": "AAAA"}, "abc")

    kept = [t for t in c.turns(ident="abc") if t["audio_b64"]]
    assert len(kept) == RECENT_AUDIO
    # The oldest lost its audio and kept its place
    assert c.turns(ident="abc")[0] == {"number": 0, "audio_b64": ""}


def test_dropping_audio_twice_over_leaves_it_alone() -> None:
    # It runs on every publish, so it meets turns it has already stripped
    c = _with({"id": "abc", "state": "running"})
    for n in range(RECENT_AUDIO + 3):
        c.publish({"number": n}, "abc")
    assert all(t.get("audio_b64", "") == "" for t in c.turns(ident="abc"))


def test_finishing_stores_the_summary_and_clears_the_flags() -> None:
    c = _with({"id": "abc", "state": "running"})
    c._redis.keys[KEY_STOP] = "1"
    c._redis.keys[KEY_HEARTBEAT] = "1"

    c.finish({"mean_wer": 0.02}, "abc")

    assert c.state("abc") == {"id": "abc", "state": "finished", "mean_wer": 0.02}
    # If these survive they kill the next conversation on its first turn
    assert not c.should_stop() and not c.alive()


def test_finishing_a_deleted_conversation_does_not_resurrect_it() -> None:
    c = _with({"id": "abc", "state": "running"})
    c.delete("abc")
    c.finish({"mean_wer": 0.0}, "abc")
    assert c.state("abc") == {}


def test_finishing_with_nothing_current_writes_nothing() -> None:
    assert _with().finish({"mean_wer": 0.0}) is None


def test_without_redis_finishing_is_a_no_op(mute: Channel) -> None:
    assert mute.finish({}) is None


# ── The listing ─────────────────────────────────────────────────────


def test_the_listing_carries_the_turn_count() -> None:
    c = _with({"id": "abc", "state": "running"})
    c.publish({"number": 1}, "abc")
    assert c.conversations() == [{"id": "abc", "state": "running", "turns_done": 1}]


def test_a_conversation_whose_contents_expired_leaves_the_index() -> None:
    c = _with({"id": "abc", "state": "running"})
    c._redis.keys.pop(_state_key("abc"))
    assert c.conversations() == []
    assert c._redis.lists[KEY_INDEX] == []


def test_without_redis_the_listing_is_empty(mute: Channel) -> None:
    assert mute.conversations() == []
    assert mute.current() is None


def test_deleting_takes_the_turns_the_state_and_the_index_entry() -> None:
    c = _with({"id": "abc", "state": "finished"})
    c.publish({"number": 1}, "abc")
    c._redis.keys[KEY_CURRENT] = "abc"

    c.delete("abc")

    assert c.conversations() == []
    assert c._redis.keys.get(KEY_CURRENT) is None
    assert c._redis.lists.get(_turns_key("abc")) is None


def test_deleting_a_running_one_also_asks_it_to_stop() -> None:
    # Removing it from the index is enough to keep it from coming back, but
    # leaving it talking to itself for nobody would waste the GPU
    c = _with({"id": "abc", "state": "running"})
    c.delete("abc")
    assert c.should_stop()


def test_deleting_them_all_empties_the_index() -> None:
    c = _with({"id": "a", "state": "finished"}, {"id": "b", "state": "finished"})
    c.delete_all()
    assert c.conversations() == []


def test_without_redis_deleting_is_a_no_op(mute: Channel) -> None:
    assert mute.delete("abc") is None


def test_sweeping_removes_keys_of_conversations_nobody_lists() -> None:
    """A safety net for whatever was left dangling before `_alive` existed."""
    c = _with({"id": "abc", "state": "running"})
    c._redis.keys[_state_key("orphan")] = json.dumps({"id": "orphan"})

    assert c.sweep() == 1
    assert c._redis.keys.get(_state_key("orphan")) is None
    assert c.state("abc")["state"] == "running"


def test_without_redis_sweeping_finds_nothing(mute: Channel) -> None:
    assert mute.sweep() == 0


# ── Jobs and the heartbeat ──────────────────────────────────────────


def test_a_requested_job_can_be_taken() -> None:
    c = _with()
    assert c.request({"opening": "hola"})
    assert c.pending()

    job = c.take_job(timeout=0)

    assert job is not None and job["opening"] == "hola"
    assert not c.pending()


def test_the_job_carries_the_id_the_page_registered() -> None:
    # Without setting it before enqueuing, the simulator invents one on start and
    # two entries are left behind: the queued one, forever, and the live one
    c = _with()
    c.request({"opening": "hola"})
    job = c.take_job(timeout=0)
    assert job is not None and job["id"] == c.current()


def test_taking_a_job_when_there_is_none_answers_nothing() -> None:
    assert _with().take_job(timeout=0) is None


def test_a_second_job_is_refused_while_one_is_queued() -> None:
    # They share the GPU, so accepting another only fills the queue. As a side
    # effect it makes double clicks harmless
    c = _with()
    assert c.request({"opening": "una"})
    assert not c.request({"opening": "otra"})


def test_a_running_conversation_with_a_heartbeat_counts_as_busy() -> None:
    c = _with({"id": "abc", "state": "running"})
    c.beat()
    assert c.alive() and c.busy()


def test_a_running_one_with_no_heartbeat_does_not_count_as_busy() -> None:
    # One left half-done because the process restarted. Letting it block the
    # whole system is worse than ignoring it
    assert not _with({"id": "abc", "state": "running"}).busy()


def test_a_finished_conversation_does_not_count_as_busy() -> None:
    c = _with({"id": "abc", "state": "finished"})
    c.beat()
    assert not c.busy()


def test_without_redis_a_job_is_never_accepted(mute: Channel) -> None:
    assert not mute.request({"opening": "hola"})
    assert not mute.pending()
    assert mute.take_job(timeout=0) is None
    assert not mute.busy()
    assert not mute.alive()
    assert mute.beat() is None


# ── Stopping ────────────────────────────────────────────────────────


def test_asking_to_stop_shows_up_in_the_state() -> None:
    # Braking can take a whole turn: without recording it, you press stop and
    # nothing happens for ten seconds, which is what a broken button looks like
    c = _with({"id": "abc", "state": "running"})
    c.ask_stop("abc")
    assert c.should_stop()
    assert c.state("abc")["state"] == "stopping"
    assert c.running("abc")


def test_asking_to_stop_a_finished_one_leaves_its_state_alone() -> None:
    c = _with({"id": "abc", "state": "finished"})
    c.ask_stop("abc")
    assert c.state("abc")["state"] == "finished"


def test_asking_to_stop_with_nothing_current_still_raises_the_flag() -> None:
    assert _with().ask_stop() is None


def test_without_redis_nothing_is_asked_to_stop(mute: Channel) -> None:
    assert mute.ask_stop() is None
    assert not mute.should_stop()
    assert not mute.running()


# ── The client itself ───────────────────────────────────────────────


def test_the_host_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert host() == "redis"
    monkeypatch.setenv("REDIS_HOST", "otro")
    assert host() == "otro"


def test_a_channel_with_no_redis_installed_keeps_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing Redis is not fatal: the simulator runs from a terminal too."""
    import builtins

    real_import = builtins.__import__

    def no_redis(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "redis":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_redis)
    assert _client() is None


def test_a_channel_that_cannot_connect_keeps_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    fake = types.ModuleType("redis")

    def explode(**kwargs: Any) -> Any:
        raise OSError("no route to host")

    fake.Redis = explode
    monkeypatch.setitem(sys.modules, "redis", fake)
    assert _client() is None


def test_a_reachable_redis_is_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    pinged: list[bool] = []

    class Reachable:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        def ping(self) -> None:
            pinged.append(True)

    fake = types.ModuleType("redis")
    fake.Redis = Reachable
    monkeypatch.setitem(sys.modules, "redis", fake)

    client = _client()

    assert client is not None and pinged == [True]
    # The socket has to outlast the longest blocking wait, or the client aborts
    # first and takes down whoever was waiting on `take_job`
    assert client.kwargs["socket_timeout"] > client.kwargs["socket_connect_timeout"]


def test_two_ids_asked_for_in_the_same_second_differ() -> None:
    # Seconds alone are not enough: requesting two conversations in a row from
    # the UI landed on the same id and one overwrote the other
    assert _new_id() != _new_id()


def test_an_id_reads_as_a_date_and_sorts_by_it() -> None:
    ident = _new_id()
    assert len(ident.split("-")) == 3
    assert ident.split("-")[0].isdigit()


def test_a_turn_that_vanishes_mid_trim_is_left_alone() -> None:
    """The list can shrink between asking its length and reading an item.

    Another process deleting the conversation while this one publishes is enough:
    `llen` says there is something to trim and `lindex` finds nothing there. It
    has to be a no-op rather than a crash on the publishing side.
    """
    c = _with({"id": "abc", "state": "running"})
    # Long enough that there is something to trim at all
    for n in range(RECENT_AUDIO + 1):
        c.publish({"number": n, "audio_b64": "AAAA"}, "abc")

    class Vanishing(FakeRedis):
        def lindex(self, key: str, index: int) -> str | None:
            return None

    c._redis.__class__ = Vanishing
    c.publish({"number": 99, "audio_b64": "AAAA"}, "abc")

    assert c.count("abc") == RECENT_AUDIO + 2
