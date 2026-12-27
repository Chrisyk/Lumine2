import hashlib
import tempfile
import time
import unittest

from PIL import Image

from sash.continuous.fsm import ContinuousSession, LocalSafety
from sash.continuous.offline import EMPTY, packed, publish, unpack

MOVE = EMPTY.replace("0 0 0", "36 0 0")
SCOPE = dict(motion=True, keys=[])
RECT = [[0, 0, 1, 1, 12]]


def frame(t=0):
    im = Image.new("RGB", (1280, 720))
    im.putpixel((0, 0), (50 + t, 10, 10))
    return im


class Trace:
    def __init__(self):
        self.calls = []
        self.raw = MOVE

    def __call__(self, messages, images, n):
        self.calls.append((messages, len(images)))
        return self.raw


def active(batch):
    return sum(bool(any(m) or keys) for m, keys in batch)


def check(s, i, im):
    b = s.step(im, i)
    assert not s.status["stopped"], s.status
    assert s.preflight(i, im) == "allow"
    for _ in b:
        assert s.valid(i)
    s.ack(i, b)
    return active(b)


class Tests(unittest.TestCase):
    def start(self, trusted=True, **kw):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.trace = Trace()
        policy = LocalSafety(frame(), SCOPE, RECT) if trusted else None
        s = ContinuousSession(d.name, self.trace, "base", safety=policy, **kw)
        self.addCleanup(s.close)
        s.grant()
        return s

    def test_absent(self):
        s = self.start(review=0.1, timeout=0.15)
        counts = [check(s, 0, frame())]
        time.sleep(0.22)
        counts += [check(s, i, frame(i % 10)) for i in range(1, 12)]
        self.assertEqual(counts, [0] + [6] * 11)
        self.assertEqual(len(self.trace.calls), 12)

    def test_closed_by_default(self):
        s = self.start(False)
        self.assertEqual([check(s, i, frame()) for i in range(3)], [0] * 3)
        self.assertEqual(len(self.trace.calls), 3)

    def test_slow_final(self):
        s = self.start(timeout=3)
        check(s, 0, frame())
        from threading import Thread

        def reader():
            r = request(s, "final")
            time.sleep(1.2)
            reply(s, r, state="terminal", scope=dict(motion=False, keys=[]))

        t = Thread(target=reader)
        t.start()
        s.finish(frame(), 1)
        t.join()
        self.assertEqual(s.status["final_review"], "declined")
        self.assertEqual(len(self.trace.calls), 1)

    def test_ambiguity(self):
        s = self.start()
        check(s, 0, frame())
        rule = {"from": "control", "op": ["switch", "control"], "when": [["index", 2]]}
        reply(s, request(s), rules=[rule, rule])
        s.job.result(2)
        self.assertEqual(check(s, 1, frame()), 6)
        self.assertEqual(check(s, 2, frame()), 0)
        self.assertEqual(request(s, "ambiguous")["frames"][-1]["index"], 2)
        self.assertEqual(len(self.trace.calls), 3)

    def test_switch_return(self):
        s = self.start(timeout=4, review=0.15)
        self.assertEqual(check(s, 0, frame()), 0)
        r = request(s)
        time.sleep(0.25)
        self.assertEqual(check(s, 1, frame(1)), 6)
        b = s.step(frame(2), 2)
        reply(
            s,
            r,
            ops=[["create", "other", "alternate"], ["push", "other"]],
            rules=[{"from": "other", "when": [["index", 5]], "op": ["pop", "control"]}],
            background=RECT,
        )
        s.job.result(2)
        self.assertEqual(s.bank.stack, ["control"])
        self.assertEqual(s.preflight(2, frame(2)), "allow")
        self.assertTrue(s.valid(2))
        s.ack(2, b)
        self.assertEqual([check(s, i, frame(i)) for i in range(3, 7)], [0, 6, 0, 6])
        users = [
            [m["observation_index"] for m in msgs if m["role"] == "user"]
            for msgs, _ in self.trace.calls
        ]
        self.assertEqual(users, [[i] for i in range(7)])
        self.assertEqual(
            [m[0]["content"] for m, _ in self.trace.calls],
            ["base"] * 3 + ["base\nalternate"] * 2 + ["base"] * 2,
        )
        self.assertEqual(s.deterministic, 1)
        self.assertEqual(s.bank.stack, ["control"])

    def test_pending(self):
        s = self.start(review=0.1)
        check(s, 0, frame())
        reply(s, request(s), state="pending")
        s.job.result(2)
        self.assertEqual(check(s, 1, frame()), 0)
        time.sleep(0.15)
        self.assertEqual(check(s, 2, frame()), 0)
        reply(s, request(s, "periodic"))
        s.job.result(2)
        self.assertEqual([check(s, i, frame()) for i in (3, 4)], [0, 6])
        self.assertEqual(len(self.trace.calls), 5)

    def test_veto(self):
        for changes in [
            dict(state="terminal"),
            dict(safety="unsafe"),
            dict(state="unknown"),
        ]:
            s = self.start()
            check(s, 0, frame())
            b = s.step(frame(), 1)
            self.assertEqual(s.preflight(1, frame()), "allow")
            reply(s, request(s), **changes)
            s.job.exception(2)
            self.assertFalse(s.valid(1))
            self.assertTrue(s.status["stopped"])
            s.ack(1, b[:2])
            s.step(frame(), 2)
            self.assertEqual(len(self.trace.calls), 2)

    def test_bad_reply(self):
        for change in [
            dict(ticket={}),
            dict(nonce="wrong"),
            dict(ops=[["create", "x", "ok"], ["push", "missing"]]),
            dict(scope={"keys": ["c"], "motion": True}),
            dict(ops=[["update", "control", 3, "bad"]]),
        ]:
            s = self.start()
            check(s, 0, frame())
            reply(s, request(s), **change)
            s.job.exception(2)
            self.assertEqual(check(s, 1, frame()), 6)
            self.assertEqual(s.discarded, 1)
            self.assertEqual(list(s.bank.contexts), ["control"])
            s.close()

    def test_late(self):
        s = self.start(timeout=0.15)
        check(s, 0, frame())
        r = request(s)
        time.sleep(0.22)
        reply(s, r, ops=[["update", "control", 1, "late"]])
        self.assertEqual(check(s, 1, frame()), 6)
        self.assertEqual(s.bank.current()["version"], 1)
        self.assertNotEqual(request(s, after=r["nonce"])["nonce"], r["nonce"])

    def test_stale_pixels(self):
        s = self.start()
        check(s, 0, frame())
        reply(s, request(s), ops=[["update", "control", 1, "late"]])
        s.job.result(2)
        self.assertEqual(check(s, 1, frame(1)), 6)
        self.assertEqual(s.discarded, 1)
        self.assertEqual(s.bank.current()["version"], 1)

    def test_guard(self):
        s = self.start()
        check(s, 0, frame())
        self.trace.raw = EMPTY.replace("<|action_end|>", "A<|action_end|>")
        self.assertEqual(check(s, 1, frame()), 0)
        self.assertEqual(s.reason, "invalid or outside scope")
        self.trace.raw = MOVE
        self.assertEqual(active(s.step(frame(), 2)), 6)
        self.assertEqual(s.preflight(2, frame(50)), "reobserve")
        s.ack(2, [])
        self.assertEqual(check(s, 3, frame()), 0)
        self.assertEqual(check(s, 4, frame(100)), 0)
        self.assertEqual(len(self.trace.calls), 5)

    def test_runtime(self):
        s = self.start(False)
        calls = []

        def provider(im, ticket, start):
            calls.append(ticket["index"])
            if len(calls) == 5:
                return None
            if im.getpixel((20, 20)) == (20, 30, 40):
                return dict(
                    safe=True,
                    ticket=ticket,
                    group="compatible",
                    scope=SCOPE,
                    background=[],
                    digest=hashlib.sha256(im.tobytes()).hexdigest(),
                    expires=start + 0.8,
                )

        s.safety = provider
        for i in range(3):
            im = frame(i * 30)
            im.putpixel((20, 20), (20, 30, 40))
            if i < 2:
                self.assertEqual(check(s, i, im), 6 * i)
            else:
                self.assertEqual(active(s.step(im, i)), 6)
                self.assertEqual(s.preflight(i, im), "reobserve")
                s.ack(i, [])
        self.assertEqual(calls, [0, 1, 1, 2, 2])

    def test_progress_and_stop(self):
        s = self.start()
        check(s, 0, frame())
        s.progress -= 61
        self.assertEqual(active(s.step(frame(), 1)), 0)
        self.assertEqual(s.reason, "no verified progress")
        s.ack(1, [])
        s.close()
        self.assertTrue(s.job.done())

    def test_exited(self):
        s = self.start(timeout=0.1)
        check(s, 0, frame())
        s.pool.shutdown()
        self.assertEqual([check(s, i, frame(i)) for i in (1, 2, 3)], [6, 6, 6])

    def test_stall(self):
        s = self.start(review=10)
        check(s, 0, frame())
        reply(s, request(s))
        s.job.result(2)
        self.assertEqual([check(s, i, frame()) for i in range(1, 13)], [6] * 12)
        self.assertEqual(request(s, "stall")["reason"], "stall")

    def test_scope_ceiling(self):
        s = self.start()
        check(s, 0, frame())
        reply(s, request(s), scope=dict(keys=[], motion=False))
        s.job.result(2)
        self.assertEqual(check(s, 1, frame()), 0)
        self.assertEqual(s.reason, "invalid or outside scope")

    def test_stale_identical_after_rule(self):
        s = self.start(review=0.1, timeout=3)
        check(s, 0, frame())
        rule = {"from": "control", "op": ["push", "other"], "when": [["index", 3]]}
        reply(s, request(s), ops=[["create", "other", "alternate"]], rules=[rule])
        s.job.result(2)
        check(s, 1, frame())
        time.sleep(0.15)
        check(s, 2, frame())
        stale = request(s, "periodic")
        self.assertEqual(stale["ticket"]["stack"], ["control"])
        self.assertEqual(check(s, 3, frame()), 0)
        self.assertEqual(s.bank.stack, ["control", "other"])
        self.assertEqual(s.deterministic, 1)
        reply(s, stale, ops=[["switch", "control"]])
        s.job.result(2)
        self.assertEqual(check(s, 4, frame()), 6)
        self.assertEqual(s.discarded, 1)
        self.assertEqual(s.bank.stack, ["control", "other"])
        self.assertEqual(
            [
                m["observation_index"]
                for m in self.trace.calls[-1][0]
                if m["role"] == "user"
            ],
            [4],
        )
        self.assertEqual(self.trace.calls[-1][0][0]["content"], "base\nalternate")

    def test_release_expiry(self):
        s = self.start()
        s.safety = LocalSafety(frame(), dict(motion=False, keys=["a"]))
        self.trace.raw = EMPTY.replace("<|action_end|>", "A<|action_end|>")
        self.assertEqual([check(s, i, frame()) for i in range(3)], [0, 1, 0])
        self.assertEqual(s.reason, "release")
        time.sleep(0.45)
        b = s.step(frame(), 3)
        self.assertEqual(active(b), 1)
        self.assertEqual(s.preflight(3, frame()), "allow")
        time.sleep(0.46)
        self.assertFalse(s.valid(3))
        s.ack(3, [])

    def test_hold_and_duplicate(self):
        s = self.start()
        check(s, 0, frame())
        r = request(s)
        reply(s, r, ops=[["update", "control", 1, "changed"]])
        s.job.result(2)
        publish(s.home / (r["nonce"] + ".json"), b"{}", True)
        check(s, 1, frame())
        check(s, 2, frame())
        self.assertEqual(s.bank.current()["version"], 2)
        s.hold()
        self.assertFalse(s.valid(2))
        s.step(frame(), 3)
        self.assertEqual(len(self.trace.calls), 3)
        with self.assertRaises(ValueError):
            s.grant()

    def test_verified_final(self):
        s = self.start()
        check(s, 0, frame())
        check(s, 1, frame())
        from threading import Thread

        def reader():
            r = request(s, "final")
            reply(
                s,
                r,
                state="terminal",
                scope=dict(motion=False, keys=[]),
                success=dict(id="control", before=0, after=2, procedure="synthetic"),
            )

        t = Thread(target=reader)
        t.start()
        s.finish(frame(1), 2)
        t.join()
        self.assertEqual(s.status["final_review"], "verified")
        self.assertEqual(s.procedures["control"]["procedure"], "synthetic")
        self.assertEqual(len(self.trace.calls), 2)


def request(s, reason=None, after=None):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        try:
            r = unpack((s.home / "request.json").read_bytes())
            if r["nonce"] != after and (not reason or reason == r["reason"]):
                return r
        except FileNotFoundError:
            pass
        time.sleep(0.005)
    raise AssertionError(reason)


def reply(s, r, **edits):
    a = dict(
        nonce=r["nonce"],
        ticket=r["ticket"],
        state="ready",
        safety="safe",
        ops=[],
        success=None,
        rules=[],
        scope=SCOPE,
    )
    a.update(edits)
    publish(s.home / (r["nonce"] + ".json"), packed(a))


if __name__ == "__main__":
    unittest.main()
