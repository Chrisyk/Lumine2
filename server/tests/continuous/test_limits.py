import time
import unittest

from . import test_fsm as t
from .test_recovery import OPS, claim


class Limits(unittest.TestCase):
    start = t.Tests.start

    def test_default_off_parity(self):
        outputs = []
        for option in ({}, {"recovery": False}):
            s = self.start(**option)
            for i in range(3):
                t.check(s, i, t.frame(i))
            r = t.request(s)
            t.reply(s, r, background=t.RECT, ops=OPS)
            s.job.result(2)
            t.check(s, 3, t.frame())
            outputs.append(t.packed([self.trace.calls, s.prior, s.bank.stack]))
            self.assertIsNone(s.recovery)
            s.close()
        self.assertEqual(*outputs)

    def test_ambiguous(self):
        s = self.start(recovery=True)
        t.check(s, 0, t.frame())
        rule = {"from": "control", "op": ["switch", "control"], "when": [["index", 2]]}
        t.reply(s, t.request(s), rules=[rule, rule])
        s.job.result(2)
        t.check(s, 1, t.frame())
        self.assertTrue(s.recovery.recent)
        self.assertEqual(t.check(s, 2, t.frame()), 0)
        self.assertEqual(s.recovery.recent, ())
        self.assertEqual(s.recovery.last, ())

    def test_lost(self):
        s = self.start(recovery=True, timeout=0.15)
        t.check(s, 0, t.frame())
        r = t.request(s)
        time.sleep(0.2)
        with self.assertRaises(ValueError):
            s.recovery.snapshot(r)
        for i in range(1, 6):
            t.check(s, i, t.frame())
        self.assertEqual(len(self.trace.calls), 6)
        self.assertGreaterEqual(s.discarded, 1)
        self.assertEqual(s.recovery.last, ())

    def test_no_outgoing_thought(self):
        s = self.start(recovery=True)
        self.trace.raw = "<|thought_start|>private words<|thought_end|>" + t.EMPTY
        t.check(s, 0, t.frame())
        r = t.request(s)
        t.check(s, 1, t.frame(6))
        a = claim(s.recovery.snapshot(r), [1])
        t.reply(s, r, background=t.RECT, recovery=a, ops=OPS)
        s.job.result(2)
        self.trace.raw = t.MOVE
        t.check(s, 2, t.frame())
        self.assertEqual(self.trace.calls[-1][1], 2)
        self.assertNotIn("private words", str(self.trace.calls[-1]))
        self.assertEqual(s.bank.history().messages, [])
        # A normal confirmed B pair retains only its own current image.
        t.check(s, 3, t.frame(20))
        q = t.request(s, after=r["nonce"])
        t.reply(s, q, owned=[[3, q["frames"][-1]["digest"], "b", 1]])
        s.job.result(2)
        t.check(s, 4, t.frame(20))
        messages, n = self.trace.calls[-1]
        self.assertEqual(n, 2)
        self.assertEqual(
            [m["observation_index"] for m in messages if m["role"] == "user"], [3, 4]
        )
        self.assertEqual(len(s.bank.history().messages[0]["content"]), 1)
        self.assertEqual(s.recovery.last, ())


if __name__ == "__main__":
    unittest.main()
