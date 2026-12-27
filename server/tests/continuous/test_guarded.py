"""Synthetic regression checks for recovery invalidation and frame ordering."""

import contextlib
import io
import tempfile
import time
import unittest

from PIL import Image

from sash.continuous import cold as server
from sash.continuous import fsm

from . import test_fsm as t


class Trace:
    def __init__(self):
        self.calls = []

    def __call__(self, messages, images, n):
        assert images == [
            server._decode_image(b["image_url"]["url"])
            for x in messages
            if x["role"] == "user"
            for b in x["content"]
            if b["type"] == "image_url"
        ]
        self.calls.append(
            [Image.open(io.BytesIO(raw)).getpixel((0, 0))[0] - 50 for raw, _ in images]
        )
        return t.MOVE


def step(s, i, x, partial=6):
    im = t.frame(x)
    b = s.step(im, i)
    assert not s.status["stopped"], s.status
    assert s.preflight(i, im) == "allow"
    assert s.valid(i)
    s.ack(i, b[:partial])
    assert server._state is None
    return t.active(b)


def reply(s, r, **kw):
    t.reply(s, r, background=t.RECT, **kw)
    try:
        s.job.result(2)
    except (ValueError, KeyError):
        pass


@contextlib.contextmanager
def start(**kw):
    with tempfile.TemporaryDirectory() as d:
        trace = Trace()
        kw.update(recovery=True)
        s = fsm.ContinuousSession(
            d,
            trace,
            "base",
            safety=t.LocalSafety(
                [t.frame(), t.frame(20), t.frame(50)], t.SCOPE, t.RECT
            ),
            **kw,
        )
        s.grant()
        try:
            step(s, 1, 0)
            a = t.request(s)
            reply(s, a, ops=[["create", "a", "one"], ["push", "a"]])
            step(s, 2, -4)
            step(s, 3, 4)
            step(s, 4, 20)
            r = t.request(s, after=a["nonce"])
            assert r["ticket"]["index"] == 4, r["ticket"]
            yield s, r, trace
        finally:
            s.close()


def snap(s, r):
    return s.recovery.snapshot(r)


def respond(s, r, rows, ids):
    d = {x["index"]: x["digest"] for x in rows}
    d.update({x["index"]: x["digest"] for x in r["frames"]})
    reply(
        s,
        r,
        ops=[["create", "b", "two"], ["switch", "b"]],
        recovery=dict(
            boundary=ids[0],
            destination=["b", 1, "two"],
            frames=[[i, d[i]] for i in ids],
            proof=rows[0]["proof"],
        ),
    )


def run(case):
    with start(**({"timeout": 1.2, "review": 0.1} if case == "expiry" else {})) as (
        s,
        r,
        tr,
    ):
        first = snap(s, r)
        safety = s.safety
        if case == "missing":
            s.safety = None
        if case == "changed":
            s.safety = t.LocalSafety([t.frame(20)], t.SCOPE, t.RECT)
        step(s, 5, 21, 3 if case == "partial" else 6)
        s.safety = safety
        step(s, 6, 22)
        step(s, 7, 23)
        current = snap(s, r)
        assert first[0]["proof"] != current[0]["proof"]
        if case in ("missing", "partial", "changed"):
            assert [f["index"] for f in current] == [6, 7]
        ids = [3, 4, 5, 6, 7] if case == "crowd" else [3, 4]
        respond(s, r, first if case == "superseded" else current, ids)
        if case == "loss":
            s.safety = None
        if case == "different":
            s.safety = t.LocalSafety(t.frame(20), t.SCOPE, t.RECT)
        step(s, 8, 24, 2 if case == "interrupt" else 6)
        s.safety = safety
        rejected = case in ("superseded", "missing", "partial", "changed")
        assert s.discarded == int(rejected)
        assert s.bank.stack[-1] == ("a" if rejected else "b")
        if rejected or case in ("loss", "different"):
            assert tr.calls[-1] == [24]
        elif case == "crowd":
            assert tr.calls[-1] == [4, 23, 24] and s.recovery.last == (3, 7)
        else:
            assert tr.calls[-1] == [4, 20, 24]
        if case == "expiry":
            time.sleep(1.5)
        for i in range(9, 12):
            step(s, i, 25)
            if case != "crowd":
                assert tr.calls[-1] == [25]


class Guarded(unittest.TestCase):
    def test_invalidation(self):
        for case in (
            "crowd",
            "expiry",
            "superseded",
            "loss",
            "different",
            "missing",
            "partial",
            "changed",
            "interrupt",
        ):
            with self.subTest(case=case):
                run(case)
