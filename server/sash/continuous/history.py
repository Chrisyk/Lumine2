"""Bounded, single-writer ownership journal for ContinuousSession."""

from collections import deque
from dataclasses import dataclass

from .bank import Bank, ReasoningHistory, require, sha


class HistoryBank(Bank):
    fast_continue = True
    proposed = None

    def _record(self, history):
        # infer appends only syntactically valid turns. Never take an older tail.
        tail = history.continuous or (
            history.reasoning[-1] if history.reasoning else []
        )
        self.proposed = (
            tail[-2:] if tail and tail[-2]["observation_index"] == self.index else None
        )

    def _confirm(self, pairs):
        # The SASH projection is closed under insertion. Adding turns can only
        # advance the last thought or crowd older items out of each suffix.
        # At most five retained pairs plus four witnessed pairs enter the merge.
        messages = self.history().messages
        turns = {
            u["observation_index"]: (u, a)
            for u, a in zip(messages[::2], messages[1::2])
        }
        for user, assistant in pairs:
            turns.setdefault(user["observation_index"], (user, assistant))
        history = ReasoningHistory(3)
        for i in sorted(turns):
            user, assistant = turns[i]
            history.append_turn(user, assistant["content"])
            history.drop_oldest_actions(max(0, history.action_frames - 2))
        self.current()["h"] = history

    def lineage(self):
        return tuple((k, self.contexts[k]["version"]) for k in self.stack)

    def command(self, op):
        # Trial contexts are deep copies. A checkpoint must not alias a later append.
        k = self.stack[-1]
        if op == ["save"]:
            h = self.history()
            digest = sha([self.lineage(), self.current()["prompt"], h.messages])
            self.saved[k] = digest, tuple(h.reasoning), tuple(h.continuous)
            return digest
        if op == ["restore", k]:
            require(k in self.saved)
            digest, reasoning, actions = self.saved[k]
            h = ReasoningHistory(3)
            h.reasoning, h.continuous = list(reasoning), list(actions)
            require(
                sha([self.lineage(), self.current()["prompt"], h.messages]) == digest
            )
            self.current()["h"] = h
            self.invalidate()
            return
        result = super().command(op)
        if op[0] in ("push", "switch", "update"):
            # A task reused under a different parent cannot inherit the old scope.
            for key, c in self.contexts.items():
                path = c.get("path", ())
                if any(self.contexts[x]["version"] != v for x, v in path) or (
                    key == self.stack[-1] and path != self.lineage()
                ):
                    c["h"] = ReasoningHistory(3)
                    self.saved.pop(key, None)
            path = self.lineage()
            for depth, active in enumerate(self.stack, 1):
                self.contexts[active]["path"] = path[:depth]
        return result

    def __init__(self, session):
        super().__init__(session)
        self.current()["path"] = self.lineage()


@dataclass(frozen=True, slots=True)
class Turn:
    index: int
    digest: str
    epoch: int
    path: tuple
    start: float
    revision: int
    pair: list


def coverage(review, owned, ops):
    """Validate a sparse attestation against the immutable request, never live pixels."""
    ticket = review.event["ticket"]
    task = ticket["stack"][-1]
    version = review.event["profiles"][task][0]
    latest = ticket["index"]
    keep = all(op[0] in ("save", "get_history", "hint") for op in ops)
    if owned == ():
        return ()
    require(review.state == "ready" and type(owned) is list and len(owned) <= 4)
    frames = {f["index"]: f for f in review.frames}
    result = []
    for item in owned:
        require(type(item) is list and len(item) == 4)
        i, digest, name, v = item
        require(
            type(i) is int
            and type(v) is int
            and (name, v) == (task, version)
            and i in frames
            and frames[i]["context"] == task
            and frames[i]["digest"] == digest
            and (not result or i > result[-1])
            and (i < latest or (keep and i == latest))
        )
        result.append(i)
    return tuple(result)


class Journal:
    def __init__(self):
        self.recent = deque(maxlen=4)
        self.pinned = {}

    def clear(self):
        self.recent.clear()
        self.pinned.clear()

    def pin(self, review):
        indices = {f["index"] for f in review.frames}
        self.pinned = {t.index: t for t in self.recent if t.index in indices}

    def append(self, turn, snapshot):
        self.recent.append(turn)
        if snapshot and snapshot.event["ticket"]["index"] == turn.index:
            self.pinned[turn.index] = turn

    def select(self, review, bank, now, ttl):
        frames = {f["index"]: f for f in review.frames}
        ticket = review.event["ticket"]
        selected = []
        for i in review.covered:
            t = self.pinned.get(i)
            if t is None or now - t.start > ttl:
                continue
            require(
                t.epoch == review.epoch
                and t.path == bank.lineage()
                and t.digest == frames[i]["digest"]
                and t.pair[0]["observation_index"] == i
                and t.start <= review.now <= now
                and (
                    t.revision == ticket["revision"] + 3
                    if i == ticket["index"]
                    else t.revision < ticket["revision"]
                )
            )
            selected.append(t)
        return selected
