"""Transactional, process-local SASH context bank."""

import copy
import hashlib
import json
import re
from threading import Lock

from .cold import ReasoningHistory, clean, infer, request, require


def packed(obj):
    return json.dumps(
        obj, separators=(",", ":"), sort_keys=True, allow_nan=False
    ).encode()


def sha(obj):
    return hashlib.sha256(packed(obj)).hexdigest()


def context(prompt, version=1):
    return dict(prompt=clean(prompt), version=version, h=ReasoningHistory(3))


def name(s):
    require(type(s) is str and re.fullmatch("[a-z][a-z0-9_]{0,23}", s))
    return s


class Bank:
    fast_continue = False

    def __init__(self, session):
        self.session = session
        self.lock = Lock()
        self.gen = 0
        self.index = self.used = -1
        self.stack = ["control"]
        self.contexts = {"control": context("")}
        self.saved = {}
        self.invalidate()

    def invalidate(self):
        self.active = False
        self.hint = ""
        self.gen += 1

    def observe(self, index, now):
        with self.lock:
            require(type(index) is int and index > self.index)
            self.index = index
            self.start = now
            self.invalidate()

    def ticket(self):
        return dict(
            session=self.session,
            index=self.index,
            revision=self.gen,
            stack=self.stack[:],
        )

    def current(self):
        return self.contexts[self.stack[-1]]

    def history(self):
        return self.current()["h"]

    def digest(self):
        c = self.current()
        return sha([self.stack[-1], c["version"], c["prompt"], c["h"].reasoning])

    def apply(self, ticket, ops, now, ttl=1):
        return self._apply(ticket, ops, now, ttl, ())

    def _apply(self, ticket, ops, now, ttl, confirmed):
        with self.lock:
            require(
                self.index >= 0
                and packed(ticket) == packed(self.ticket())
                and 0 <= now - self.start <= ttl
            )
            require(
                type(ops) is list and 1 <= len(ops) <= 12 and len(packed(ops)) <= 16384
            )
            if self.fast_continue and not confirmed and ops == [["continue"]]:
                # Continuous fast path. The only operation is arming this turn.
                self.active = True
                self.gen += 1
                return [None]
            trial = copy.copy(self)
            trial.contexts = copy.deepcopy(self.contexts)
            trial.stack = self.stack[:]
            trial.saved = self.saved.copy()
            if confirmed:
                trial._confirm(confirmed)
            results = []
            for op in ops:
                require(type(op) is list)
                results.append(trial.command(op))
            trial.gen += 1
            self.__dict__.update(vars(trial))
            return results

    def command(self, op):
        match op:
            case ["create", k, p]:
                require(name(k) not in self.contexts and len(self.contexts) < 10)
                self.contexts[k] = context(p)
            case ["update", k, v, p]:
                require(
                    name(k) in self.contexts
                    and type(v) is int
                    and self.contexts[k]["version"] == v
                )
                self.contexts[k] = context(p, v + 1)
                self.saved.pop(k, None)
                self.invalidate()
            case ["push", k] | ["switch", k]:
                require(name(k) in self.contexts)
                if op[0] == "switch":
                    self.stack = ["control"]
                if k != "control":
                    require(k not in self.stack and len(self.stack) < 6)
                    self.stack.append(k)
                else:
                    require(op[0] == "switch")
                self.invalidate()
            case ["pop", k]:
                require(len(self.stack) > 1 and self.stack[-2] == k)
                self.stack.pop()
                self.invalidate()
            case ["save"]:
                self.saved[self.stack[-1]] = (
                    self.digest(),
                    copy.deepcopy(self.history().reasoning),
                )
                return self.digest()
            case ["restore", k]:
                require(k == self.stack[-1] and k in self.saved)
                digest, pairs = self.saved[k]
                h = ReasoningHistory(3)
                for u, a in pairs:
                    h.append_turn(u, a["content"])
                self.current()["h"] = h
                require(self.digest() == digest)
                self.invalidate()
            case ["get_history"]:
                return copy.deepcopy(self.history().messages)
            case ["hint", s]:
                self.hint = clean(s)
            case ["hold"]:
                self.invalidate()
            case ["continue"]:
                self.active = True
            case _:
                raise ValueError("unsupported command")

    def turn(self, body, decoder):
        system, user, n = request(body)
        with self.lock:
            require(
                self.active
                and self.index == user["observation_index"]
                and self.used != self.index
            )
            self.used = self.index
            prompt = "\n".join(
                filter(None, [system, self.current()["prompt"], self.hint])
            )
            self.invalidate()
            gen = self.gen
            history = copy.deepcopy(self.history())
        reply = infer(history, prompt, user, n, decoder)
        with self.lock:
            require(gen == self.gen)
            self._record(history)
            self.gen += 1
            return reply

    def _record(self, history):
        self.current()["h"] = history
