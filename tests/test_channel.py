"""Channel tests. No Redis: a stub with the handful of commands it uses."""

from __future__ import annotations

import json
from typing import Any

from fluent_speak.channel import KEY_HEARTBEAT, KEY_INDEX, QUEUE_GRACE_S, Channel, _state_key


class StubClient:
    """The little bit of Redis the index needs: one list and a few keys."""

    def __init__(self) -> None:
        self.index: list[str] = []
        self.keys: dict[str, Any] = {}
        self.jobs: list[str] = []

    # ── lists ────────────────────────────────────────────────────────
    def lrange(self, key: str, start: int, end: int) -> list[str]:
        return self.index if key == KEY_INDEX else []

    def lrem(self, key: str, count: int, value: str) -> None:
        if key == KEY_INDEX and value in self.index:
            self.index.remove(value)

    def lpos(self, key: str, value: str) -> int | None:
        if key != KEY_INDEX or value not in self.index:
            return None
        return self.index.index(value)

    def llen(self, key: str) -> int:
        return 0

    def rpush(self, key: str, value: str) -> None:
        self.jobs.append(value)

    def lpush(self, key: str, value: str) -> None:
        if key == KEY_INDEX:
            self.index.insert(0, value)

    # ── keys ─────────────────────────────────────────────────────────
    def get(self, key: str) -> Any:
        return self.keys.get(key)

    def set(self, key: str, value: Any, ex: int | None = None) -> None:
        self.keys[key] = value

    def delete(self, *keys: str) -> None:
        for k in keys:
            self.keys.pop(k, None)

    def expire(self, key: str, ttl: int) -> None:
        pass


def _with(*convs: dict) -> Channel:
    """A channel holding the given conversations, and nobody running them."""
    client = StubClient()
    for conv in convs:
        client.index.append(conv["id"])
        client.keys[_state_key(conv["id"])] = json.dumps(conv)
    return Channel(client)


# ── Deleted while running ───────────────────────────────────────────


def test_a_listed_conversation_is_not_deleted() -> None:
    assert not _with({"id": "abc", "state": "running"}).deleted("abc")


def test_one_removed_from_the_index_counts_as_deleted() -> None:
    # This is what "Borrar todas" does while the simulator is still running it
    assert _with({"id": "abc", "state": "running"}).deleted("otra")


def test_without_redis_nothing_was_deleted(monkeypatch) -> None:
    # With no channel there is no list to be removed from: the loop has to go on.
    # The patch is what guarantees there is none, even on a machine running one
    monkeypatch.setattr("fluent_speak.channel._client", lambda: None)
    c = Channel()
    assert not c.available
    assert not c.deleted("abc")


# ── Rescuing the stale ones ─────────────────────────────────────────


def test_a_running_one_with_no_heartbeat_is_rescued() -> None:
    c = _with({"id": "abc", "state": "running"})
    assert c.rescue_stale() == ["abc"]
    assert c.state("abc")["state"] == "finished"


def test_a_just_queued_one_is_left_alone() -> None:
    # The bug that made Arrancar look broken: between requesting it and the
    # simulator picking it up there is no heartbeat, and the page rescued the
    # conversation it had just started
    import time

    c = _with({"id": "abc", "state": "queued", "queued_at": time.time()})
    assert c.rescue_stale() == []
    assert c.state("abc")["state"] == "queued"


def test_one_queued_with_nobody_to_pick_it_up_is_rescued_in_the_end() -> None:
    import time

    c = _with({"id": "abc", "state": "queued", "queued_at": time.time() - QUEUE_GRACE_S - 1})
    assert c.rescue_stale() == ["abc"]


def test_with_a_live_simulator_nothing_is_rescued() -> None:
    c = _with({"id": "abc", "state": "running"})
    c._redis.keys[KEY_HEARTBEAT] = "1"
    assert c.rescue_stale() == []


def test_starting_keeps_what_the_job_was_requested_with() -> None:
    # The simulator only knows the four things it needs to run; the nudge, the
    # closing phrase and the profiles come from the request and must survive
    c = _with()
    c.request({"opening": "hola", "turns": 0, "nudge": 10, "frase_final": "IDEA ELEGIDA"})
    ident = c.current()
    c.start({"id": ident, "a": "Agente 1", "b": "Agente 2", "turns": 0, "opening": "hola"})
    state = c.state(ident)
    assert state["state"] == "running"
    assert state["nudge"] == 10 and state["frase_final"] == "IDEA ELEGIDA"
