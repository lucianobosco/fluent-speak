"""Cross-process channel, so a conversation can be watched while it happens.

The simulator runs in its own process, with the models and the GPU. The UI runs
in another one and must not load anything. So a channel is needed, and neither
of the obvious options works: a file is crude and forces a disk round-trip for
something ephemeral, and loading the models into the page is out of the question.

Redis plays the part of the channel: the simulator pushes every turn onto a
list and the UI reads the whole list every couple of seconds. No server to
write, no lifecycle to manage and no Docker socket exposed to anyone.

If Redis is missing, all of this degrades into doing nothing: the simulator
still works from the terminal and the tests don't need a running service.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

# What travels through Redis: JSON objects, decoded.
Json = dict[str, Any]

# Every conversation lives in its own set of keys, and there is an index with
# all of them so they can be listed and deleted. There used to be a single slot
# and each conversation silently overwrote the previous one.
KEY_INDEX = "fluent-speak:convs"
KEY_CURRENT = "fluent-speak:current"
# Job queue: the UI asks for a conversation, the simulator brings it up. That is
# what keeps the Start button from having to load a single model in the page.
KEY_JOBS = "fluent-speak:jobs"
KEY_STOP = "fluent-speak:stop"
# Heartbeat of the simulator while it works. It expires on its own, and that is
# exactly why it is useful: if the process dies or restarts halfway through a
# conversation, the heartbeat goes silent and that conversation stops counting
# as "running". Without this it stayed "running" forever and blocked every
# conversation after it.
KEY_HEARTBEAT = "fluent-speak:heartbeat"
HEARTBEAT_S = 45

# How long they live if nobody deletes them. One day: long enough to come back
# and look at them tomorrow, short enough that they don't pile up unchecked.
# They can also be deleted by hand.
TTL_S = 60 * 60 * 24

# The longest `take_job` will ever stay blocked waiting for a job
MAX_WAIT_S = 10

# How long a conversation is allowed to sit queued before it counts as
# abandoned. A queued one has no heartbeat yet —nobody is running it— so
# without this grace period the page rescued the very conversation it had just
# requested, in the gap between `request` and the simulator's first beat.
QUEUE_GRACE_S = 60

# How many turns keep their audio. The text is always kept in full; the audio is
# around 60 KB per turn, so an open-ended conversation would fill Redis on its
# own. The old ones have already been listened to.
RECENT_AUDIO = 40


def _turns_key(ident: str) -> str:
    return f"fluent-speak:conv:{ident}:turns"


def _state_key(ident: str) -> str:
    return f"fluent-speak:conv:{ident}:state"


def host() -> str:
    return os.getenv("REDIS_HOST", "redis")


def _client() -> Any | None:
    """The client, or None if Redis cannot be reached.

    A missing Redis is not a fatal error: the simulator has to be able to run
    from the terminal on a machine with no such service running.
    """
    try:
        import redis
    except ImportError:
        return None
    try:
        # The socket has to outlast the longest blocking wait (`take_job`), or
        # the client itself aborts first with a TimeoutError and takes down
        # whoever was waiting.
        client = redis.Redis(
            host=host(),
            port=6379,
            decode_responses=True,
            socket_connect_timeout=2,
            socket_timeout=MAX_WAIT_S + 5,
        )
        client.ping()
        return client
    except Exception:  # noqa: BLE001 - work carries on without a channel
        return None


class Channel:
    """Publishes and reads turns. With no Redis it keeps quiet and breaks nothing."""

    def __init__(self, client: Any | None = None) -> None:
        self._redis = client if client is not None else _client()

    @property
    def available(self) -> bool:
        return self._redis is not None

    def _register(self, ident: str) -> None:
        """Puts the conversation in the index exactly once.

        One queued from the UI is registered when it is requested and again
        when it starts; without this it would show up twice in the list.
        """
        redis = self._redis
        if redis is None:
            return
        redis.lrem(KEY_INDEX, 0, ident)
        redis.lpush(KEY_INDEX, ident)
        redis.expire(KEY_INDEX, TTL_S)

    def start(self, meta: Json) -> str:
        """Opens a new conversation. It does not overwrite the previous ones."""
        ident = meta.get("id") or _new_id()
        if not self._redis:
            return ident
        self._register(ident)
        self._redis.set(KEY_CURRENT, ident, ex=TTL_S)
        # Merged, not replaced: whoever starts it only knows the four things it
        # needs to run, and writing just those threw away everything the job was
        # requested with —the nudge, the closing phrase, the two profiles— so
        # there was no way to tell afterwards what a conversation had been
        # launched with.
        previous = self.state(ident)
        self._redis.set(
            _state_key(ident),
            json.dumps({**previous, **meta, "id": ident, "state": "running"}),
            ex=TTL_S,
        )
        return ident

    def _alive(self, ident: str) -> bool:
        """Whether the conversation is still in the index, i.e. nobody deleted it.

        This has to be asked before writing: if a conversation is deleted while
        the simulator is still running it, the next turn would recreate its keys
        and leave a zombie outside the index — invisible in the list and taking
        up Redis all the same.
        """
        redis = self._redis
        return redis is not None and redis.lpos(KEY_INDEX, ident) is not None

    def deleted(self, ident: str | None = None) -> bool:
        """Whether the conversation was removed from the list while it was running.

        `publish` and `finish` already refuse to write for a deleted
        conversation, but refusing to write is not the same as stopping: the
        loop went on thinking and speaking into the void, holding the GPU and
        the queue behind it. Whoever is running it has to ask this and stop.
        """
        if not self._redis:
            return False
        ident = ident or self.current()
        if not ident:
            return False
        return not self._alive(ident)

    def publish(self, turn: Json, ident: str | None = None) -> None:
        if not self._redis:
            return
        ident = ident or self.current()
        if not ident or not self._alive(ident):
            return
        self._redis.rpush(_turns_key(ident), json.dumps(turn, ensure_ascii=False))
        self._redis.expire(_turns_key(ident), TTL_S)
        self._drop_old_audio(ident)

    def _drop_old_audio(self, ident: str) -> None:
        """Strips the audio from turns that have already scrolled past.

        Without this an unbounded conversation grows forever: the text of a turn
        is a few hundred bytes, its audio some sixty thousand.
        """
        redis = self._redis
        if redis is None:
            return
        index = redis.llen(_turns_key(ident)) - RECENT_AUDIO - 1
        if index < 0:
            return
        raw = redis.lindex(_turns_key(ident), index)
        if not raw:
            return
        old = json.loads(raw)
        if not old.get("audio_b64"):
            return
        old["audio_b64"] = ""
        redis.lset(_turns_key(ident), index, json.dumps(old, ensure_ascii=False))

    def finish(self, summary: Json, ident: str | None = None) -> None:
        if not self._redis:
            return
        # The stop flag and the heartbeat are cleared even if the conversation is
        # already gone: if they survive, they kill the next one on its first turn
        self._redis.delete(KEY_STOP, KEY_HEARTBEAT)
        ident = ident or self.current()
        if not ident or not self._alive(ident):
            return
        previous = self.state(ident)
        self._redis.set(
            _state_key(ident),
            json.dumps({**previous, **summary, "id": ident, "state": "finished"}),
            ex=TTL_S,
        )

    def current(self) -> str | None:
        return self._redis.get(KEY_CURRENT) if self._redis else None

    def conversations(self) -> list[Json]:
        """Every live conversation, newest first."""
        if not self._redis:
            return []
        listed = []
        for ident in self._redis.lrange(KEY_INDEX, 0, -1):
            state = self.state(ident)
            if not state:
                # Its contents expired: drop it from the index while passing by
                self._redis.lrem(KEY_INDEX, 0, ident)
                continue
            listed.append({**state, "id": ident, "turns_done": self.count(ident)})
        return listed

    def delete(self, ident: str) -> None:
        """Deletes a whole conversation: its turns, its state and its index entry.

        If it was running, it is also asked to stop. Removing it from the index
        is enough to keep it from coming back — `_alive` checks that before every
        write — but leaving it talking to itself for nobody would waste GPU.
        """
        if not self._redis:
            return
        running = self.running(ident)
        self._redis.lrem(KEY_INDEX, 0, ident)
        self._redis.delete(_turns_key(ident), _state_key(ident))
        if self.current() == ident:
            self._redis.delete(KEY_CURRENT)
        if running:
            self.ask_stop()

    def sweep(self) -> int:
        """Sweeps away keys of conversations that are no longer in the index.

        A safety net for whatever was left dangling before `_alive` existed.
        Returns how many it cleaned up.
        """
        if not self._redis:
            return 0
        alive_ids = set(self._redis.lrange(KEY_INDEX, 0, -1))
        orphans = {
            k.split(":")[2] for k in self._redis.scan_iter("fluent-speak:conv:*")
        } - alive_ids
        for ident in orphans:
            self._redis.delete(_turns_key(ident), _state_key(ident))
        return len(orphans)

    def delete_all(self) -> None:
        for conv in self.conversations():
            self.delete(conv["id"])

    def turns(self, since: int = 0, ident: str | None = None) -> list[Json]:
        """The turns published from the requested one onwards.

        With `since` the UI asks only for what is new. Fetching all of them on
        every refresh meant moving the whole audio every couple of seconds, and
        with the voices that return WAV that is megabytes per poll.
        """
        ident = ident or self.current()
        if not self._redis or not ident:
            return []
        return [json.loads(x) for x in self._redis.lrange(_turns_key(ident), since, -1)]

    def count(self, ident: str | None = None) -> int:
        ident = ident or self.current()
        return self._redis.llen(_turns_key(ident)) if self._redis and ident else 0

    def state(self, ident: str | None = None) -> Json:
        ident = ident or self.current()
        if not self._redis or not ident:
            return {}
        raw = self._redis.get(_state_key(ident))
        return json.loads(raw) if raw else {}

    def running(self, ident: str | None = None) -> bool:
        return self.state(ident).get("state") in ("running", "stopping")

    # ── Jobs ────────────────────────────────────────────────────────

    def beat(self) -> None:
        """The simulator reports that it is still alive. Called on every turn."""
        if self._redis:
            self._redis.set(KEY_HEARTBEAT, "1", ex=HEARTBEAT_S)

    def alive(self) -> bool:
        """Whether a simulator is actually working right now."""
        return bool(self._redis and self._redis.get(KEY_HEARTBEAT))

    def busy(self) -> bool:
        """Whether something is already requested or **really** running.

        Jobs are served one at a time — they share the GPU — so accepting
        another one while there is one in flight only fills the queue. As a side
        effect it also makes double clicks harmless: Streamlit can resubmit a
        form when a rerun is triggered right afterwards.

        One in "running" **with no heartbeat** does not count: that is one left
        half-done because the process restarted, and letting it block the whole
        system is worse than ignoring it.
        """
        if self.pending():
            return True
        return self.alive() and any(
            x.get("state") in ("running", "stopping") for x in self.conversations()
        )

    def request(self, job: Json) -> bool:
        """Requests a conversation. The simulator brings it up, not the UI."""
        if not self._redis or self.busy():
            return False
        self._redis.delete(KEY_STOP)
        # The identifier is SET before enqueuing. Otherwise the job travels
        # without an id, the simulator makes one up when it starts, and two
        # entries are left behind: the one the UI registered, queued forever,
        # and the one that actually runs. That is what showed up as duplicated
        # conversations.
        ident = job.setdefault("id", _new_id())
        self._redis.rpush(KEY_JOBS, json.dumps(job, ensure_ascii=False))
        self._redis.expire(KEY_JOBS, TTL_S)
        self._register(ident)
        self._redis.set(KEY_CURRENT, ident, ex=TTL_S)
        self._redis.set(
            _state_key(ident),
            json.dumps({**job, "state": "queued", "queued_at": time.time()}),
            ex=TTL_S,
        )
        return True

    def pending(self) -> bool:
        """Whether a job is waiting for someone to pick it up."""
        return bool(self._redis and self._redis.llen(KEY_JOBS))

    def take_job(self, timeout: int = MAX_WAIT_S) -> Json | None:
        """Waits for a job. Used by the simulator, not by the UI."""
        if not self._redis:
            return None
        reply = self._redis.blpop(KEY_JOBS, timeout=timeout)
        return json.loads(reply[1]) if reply else None

    def ask_stop(self, ident: str | None = None) -> None:
        """Asks to stop and makes it visible: braking can take a whole turn.

        Without recording it in the state, you press Parar and nothing happens
        for five or ten seconds, which is exactly what a broken button looks like.
        """
        if not self._redis:
            return
        self._redis.set(KEY_STOP, "1", ex=TTL_S)
        ident = ident or self.current()
        if ident and self._alive(ident):
            state = self.state(ident)
            if state.get("state") == "running":
                self._redis.set(
                    _state_key(ident),
                    json.dumps({**state, "state": "stopping"}),
                    ex=TTL_S,
                )

    def should_stop(self) -> bool:
        """Checked by the simulator between one turn and the next."""
        return bool(self._redis and self._redis.get(KEY_STOP))

    def rescue_stale(self) -> list[str]:
        """Closes the ones left running with nobody running them.

        The simulator calls it on startup —if the process died halfway through a
        conversation, that one stayed "running" and blocked every new one— but
        so does the page, on every pass, which is what makes the queued case
        delicate: a conversation that has just been requested has no heartbeat
        either, because nobody has picked it up yet. Rescuing it there killed
        the conversation the user had just started. Hence the grace period.
        """
        if not self._redis or self.alive():
            return []
        rescued = []
        now = time.time()
        for conv in self.conversations():
            state = conv.get("state")
            if state == "queued" and now - float(conv.get("queued_at") or 0) < QUEUE_GRACE_S:
                continue
            if state in ("running", "queued"):
                self.finish({"error": "interrupted: the simulator restarted"}, conv["id"])
                rescued.append(conv["id"])
        self._redis.delete(KEY_STOP)
        return rescued


def _new_id() -> str:
    """A readable, sortable identifier.

    Seconds alone are not enough: requesting two conversations in a row from the
    UI lands on the same second and both share an id, so one overwrites the
    other. The random suffix avoids that without losing the fact that the name
    reads well and sorts by date.
    """
    from datetime import UTC, datetime
    from secrets import token_hex

    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + token_hex(2)
