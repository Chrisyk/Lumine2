"""Separate offline review process. No decoder, evaluator or control handles."""

import base64
import io
import re
import secrets
import sys
import time
from pathlib import Path

from PIL import Image, ImageStat

from .bank import clean, name, packed, require, sha
from .channel import publish, read, record, unpack
from .contracts import STANDARD
from .guard import background, equivalent, scope


def condition(c, f):
    require(type(c) is list)
    match c:
        case ["digest", d]:
            require(re.fullmatch("[0-9a-f]{64}", d))
            return f["digest"] == d
        case ["changed", v]:
            require(type(v) is bool)
            return f["changed"] == v
        case ["still" | "index", n]:
            require(type(n) is int and 0 <= n < 2**53)
            return f[c[0]] >= n
        case ["rgb", x, y, w, h, r, g, b, t]:
            require(
                all(type(i) is int and i >= 0 for i in c[1:])
                and max(r, g, b, t) <= 255
                and w * h > 0
            )
            with Image.open(
                io.BytesIO(base64.b64decode(f["image"].split(",")[1]))
            ) as im:
                require(x + w <= im.width and y + h <= im.height)
                mean = ImageStat.Stat(im.crop((x, y, x + w, y + h))).mean
                return all(abs(a - b) <= t for a, b in zip(mean, (r, g, b)))
        case _:
            raise ValueError("condition")


def match_rule(rule, f):
    require(set(rule) == {"from", "when", "op"})
    name(rule["from"])
    op = rule["op"]
    require(type(op) is list and len(op) == 2 and op[0] in ("push", "pop", "switch"))
    name(op[1])
    require(type(rule["when"]) is list and 1 <= len(rule["when"]) <= 4)
    return all([condition(c, f) for c in rule["when"]])


def unframe(f):
    return Image.open(io.BytesIO(base64.b64decode(f["image"].split(",")[1])))


class Policy:
    def __init__(self, review=3):
        self.review = review
        self.frames = []
        self.rules = []
        self.state = "pending"
        self.last = -100
        self.cert = None
        self.rects = []
        self.reference = None
        self.scope = {"keys": [], "motion": False}
        self.actions = 0
        self.idle = 0

    def inspect(self, event, now):
        self.event = event
        f = event["frame"]
        same = bool(self.frames and self.frames[-1]["digest"] == f["digest"])
        f["still"] = self.frames[-1]["still"] + 1 if same else 1
        f["context"] = event["ticket"]["stack"][-1]
        self.frames = (self.frames + [f])[-4:]
        self.actions += int(any(any(m) or k for m, k in f["prior"]))
        self.idle = self.idle + 1 if same else 0
        self.now = now
        if event.get("final"):
            return "final"
        if event.get("reobserve"):
            return "reobserve"
        if f["digest"] != self.cert:
            if not self.rects or not equivalent(self.reference, unframe(f), self.rects):
                return "novel"
        if self.idle >= 15 or self.actions >= 8:
            return "stall"
        active = f["context"]
        hits = [r["op"] for r in self.rules if r["from"] == active and match_rule(r, f)]
        if len(hits) > 1:
            return "ambiguous"
        if now - self.last >= self.review:
            return "periodic"
        return hits if self.state == "ready" else []

    def accept(self, a):
        rects = background(a.pop("background", []))
        require(set(a) == set(["safety", "state", "ops", "scope", "rules", "success"]))
        require(
            a["safety"] == "safe" and a["state"] in ("ready", "pending", "terminal")
        )
        scope(a["scope"])
        require(type(a["ops"]) is list and len(a["ops"]) <= 9)
        for op in a["ops"]:
            require(
                type(op) is list
                and op
                and op[0]
                in [
                    "create",
                    "update",
                    "switch",
                    "push",
                    "pop",
                    "save",
                    "restore",
                    "hint",
                    "get_history",
                ]
            )
        require(type(a["rules"]) is list and len(a["rules"]) <= 8)
        f = self.frames[-1]
        for rule in a["rules"]:
            match_rule(rule, f)
        if self.event.get("final"):
            require(
                a["state"] == "terminal"
                and not a["ops"]
                and not a["rules"]
                and a["scope"] == {"keys": [], "motion": False}
            )
        success = a["success"]
        procedure = None
        if success is not None:
            require(set(success) == {"id", "before", "after", "procedure"})
            require(
                name(success["id"]) == f["context"] and success["after"] == f["index"]
            )
            before = next(
                (x for x in self.frames[:-1] if x["index"] == success["before"]), None
            )
            require(
                before
                and before["context"] == f["context"]
                and before["digest"] != f["digest"]
            )
            require(
                any(
                    any(m) or keys
                    for x in self.frames
                    if x["index"] > before["index"] and x["context"] == f["context"]
                    for m, keys in x["prior"]
                )
            )
            require(clean(success["procedure"]).strip())
            procedure = [
                f["context"],
                dict(procedure=success["procedure"], proof=sha([self.frames, success])),
            ]
        self.last = self.now
        self.cert = f["digest"]
        self.rects = rects
        self.reference = unframe(f) if rects else None
        self.scope = a["scope"]
        self.rules = a["rules"]
        self.state = a["state"]
        self.actions = self.idle = 0
        return dict(ops=a["ops"], procedure=procedure)


def exchange(home, policy, reason, timeout, *, cancel=None, contract=STANDARD):
    e = policy.event
    nonce = secrets.token_hex(24)
    if getattr(policy, "recovering", False):
        policy.nonce = nonce
    req = dict(
        nonce=nonce,
        ticket=e["ticket"],
        reason=reason,
        frames=policy.frames,
        memory=dict(
            profiles=e["profiles"], procedures=e["procedures"], rules=policy.rules
        ),
        history=e["history"],
        instruction=e["instruction"],
        timeout=timeout,
        contract=contract,
    )
    data = packed(req)
    record(home, "screen", "request", data)
    end = time.monotonic() + timeout
    publish(home / "request.json", data, True)
    path = home / (nonce + ".json")
    while time.monotonic() < end:
        try:
            raw = read(path)
        except FileNotFoundError:
            if cancel is None:
                time.sleep(0.01)
            elif cancel.wait(0.01):
                raise InterruptedError
            continue
        record(home, "model", "review", raw)
        a = unpack(raw)
        require(
            time.monotonic() < end
            and a.pop("nonce") == nonce
            and packed(a.pop("ticket")) == packed(e["ticket"])
        )
        return policy.accept(a)
    raise TimeoutError("missing review")


def main():
    home = Path(sys.argv[1])
    policy = Policy(float(sys.argv[2]))
    while line := sys.stdin.buffer.readline(5000000):
        mode = "deterministic"
        try:
            e = unpack(line)
            reason = policy.inspect(e, time.monotonic())
            if type(reason) is str:
                mode = "reasoning"
                result = exchange(home, policy, reason, e["timeout"])
                policy.last = time.monotonic()
            else:
                result = dict(ops=reason, procedure=None)
            result.update(
                ticket=e["ticket"],
                state=policy.state,
                scope=policy.scope,
                mode=mode,
                background=policy.rects,
                cert=policy.cert,
                expires=policy.last + policy.review,
            )
        except Exception as exc:
            result = dict(error=type(exc).__name__, mode=mode)
        record(home, "model" if mode == "reasoning" else "screen", "decision", result)
        sys.stdout.buffer.write(packed(result) + b"\n")
        sys.stdout.buffer.flush()


if __name__ == "__main__":
    main()
