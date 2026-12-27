import unittest

from . import test_fsm as t


def indices(messages):
    return [u["observation_index"] for u in messages if u["role"] == "user"]


class History(unittest.TestCase):
    start = t.Tests.start

    def test_held_return(self):
        s = self.start()
        r = None
        for j, ops in enumerate(
            [
                [["create", "a", "one"], ["push", "a"]],
                [],
                [["create", "b", "two"], ["push", "b"]],
                [],
                [["pop", "a"]],
            ]
        ):
            i = 2 * j + 1
            t.check(s, i, t.frame(j))
            r = t.request(s, after=r["nonce"] if j else None)
            owned = [[i, r["frames"][-1]["digest"], "a", 1]] if i == 3 else []
            t.reply(s, r, owned=owned, ops=ops + [["hint", "once"]])
            s.job.result(2)
            t.check(s, i + 1, t.frame(j))
        self.assertEqual(indices(self.trace.calls[-1][0]), [3, 10])

    def answer(self, s, ops=None, **kw):
        r = t.request(s, after=getattr(self, "nonce", None))
        self.nonce = r["nonce"]
        if "owned" not in kw and all(op[0] in ("hint", "save") for op in ops or []):
            f = r["frames"][-1]
            k = f["context"]
            kw["owned"] = [[f["index"], f["digest"], k, r["memory"]["profiles"][k][0]]]
        t.reply(s, r, ops=ops or [], **kw)
        s.job.result(2)

    def history(self, s):
        return indices(s.bank.history().messages)

    def test_held_covered(self):
        s = self.start()
        for i in (1, 3, 5, 7, 9):
            t.check(s, i, t.frame(i))
            if i == 5:
                r = t.request(s, after=self.nonce)
                self.assertEqual([x["index"] for x in r["frames"]], [2, 3, 4, 5])
                self.answer(
                    s,
                    [["create", "b", "same"], ["push", "b"]],
                    owned=[[4, r["frames"][-2]["digest"], "a", 1]],
                )
                self.assertEqual(self.history(s), [3])
            else:
                self.answer(
                    s,
                    {
                        1: [["create", "a", "same"], ["push", "a"]],
                        9: [["pop", "a"]],
                    }.get(i, [["hint", "once"]]),
                )
            t.check(s, i + 1, t.frame(i))
        self.assertEqual(indices(self.trace.calls[-1][0]), [3, 4, 10])
        self.assertEqual(self.history(s), [3, 4])
        self.assertEqual(indices(s.bank.contexts["b"]["h"].messages), [7])

    def test_unattested_keep(self):
        s = self.start()
        t.check(s, 0, t.frame())
        t.reply(s, t.request(s), ops=[["hint", "one"]])
        s.job.result(2)
        t.check(s, 1, t.frame())
        self.assertEqual(self.history(s), [])
        self.assertEqual(indices(self.trace.calls[-1][0]), [1])

    def test_aba_while_reviewing(self):
        s = self.start()
        for i in range(3):
            t.check(s, i, t.frame(i % 2))
        self.answer(s, [["hint", "late"]])
        t.check(s, 3, t.frame())
        self.assertEqual(s.discarded, 1)
        self.assertEqual(self.history(s), [])
        self.assertEqual(self.trace.calls[-1][0][0]["content"], "base")

    def test_delay_pin_and_recovery(self):
        s = self.start()
        for i in range(12):
            t.check(s, i, t.frame())
        self.assertEqual(self.history(s), [])
        self.assertEqual(len(s.journal.recent), 4)
        self.assertEqual(list(s.journal.pinned), [0])
        self.answer(s)
        t.check(s, 12, t.frame())
        self.assertEqual(self.history(s), [0])
        t.check(s, 13, t.frame(1))
        self.answer(s, [["hint", "once"]])
        t.check(s, 14, t.frame(1))
        self.assertEqual(self.history(s), [0, 13])
        self.assertEqual(len(self.trace.calls), 15)

    def test_post_ack_and_interrupt(self):
        for n in (2, 6):
            s = self.start()
            b = s.step(t.frame(), 0)
            self.answer(s)
            self.assertEqual(self.history(s), [])
            self.assertEqual(s.preflight(0, t.frame()), "allow")
            s.ack(0, b[:n])
            self.assertEqual(self.history(s), [])
            t.check(s, 1, t.frame())
            self.assertEqual(self.history(s), [0] if n == 6 else [])
            s.close()

    def test_nested_save_restore_update(self):
        s = self.start()

        def pair(i, ops):
            t.check(s, i, t.frame(i))
            self.answer(s, ops)
            t.check(s, i + 1, t.frame(i))

        pair(0, [["create", "a", "alpha"], ["push", "a"]])
        pair(2, [["save"]])
        pair(4, [])
        self.assertEqual(self.history(s), [2, 4])
        pair(6, [["create", "b", "beta"], ["push", "b"]])
        pair(8, [["save"]])
        pair(10, [["pop", "a"], ["restore", "a"]])
        self.assertEqual(self.history(s), [2])
        pair(12, [["update", "a", 1, "alpha"]])
        self.assertEqual(self.history(s), [])
        self.assertEqual(s.bank.saved, {})
        pair(14, [["push", "b"], ["restore", "b"]])
        self.assertEqual(s.discarded, 1)
        self.assertEqual(s.bank.stack, ["control", "a"])
        pair(16, [["switch", "b"]])
        self.assertEqual(self.history(s), [])

    def test_identical_image_sparse_coverage(self):
        s = self.start()
        t.check(s, 0, t.frame())
        self.answer(s, owned=[])
        for i in (1, 2, 3):
            t.check(s, i, t.frame())
        s.policy.last -= 10
        t.check(s, 4, t.frame())
        r = t.request(s, after=self.nonce)
        d = r["frames"][-1]["digest"]
        self.answer(s, owned=[[i, d, "control", 1] for i in (1, 3)])
        t.check(s, 5, t.frame())
        self.assertEqual(self.history(s), [1, 3])
        self.assertEqual(indices(self.trace.calls[-1][0]), [1, 3, 5])

    def test_malformed_evidence(self):
        for field, value in enumerate([True, "wrong", "alias", 2]):
            s = self.start()
            t.check(s, 0, t.frame())
            r = t.request(s)
            item = [0, r["frames"][0]["digest"], "control", 1]
            item[field] = value
            t.reply(s, r, owned=[item])
            self.assertIsInstance(s.job.exception(2), ValueError)
            t.check(s, 1, t.frame())
            self.assertEqual(s.discarded, 1)
            self.assertEqual(self.history(s), [])
            s.close()

    def test_snapshot_thought_and_recent(self):
        s = self.start()
        thought = "<|thought_start|>verified<|thought_end|>" + t.EMPTY
        for i in range(0, 10, 2):
            self.trace.raw = thought if i == 0 else t.EMPTY
            t.check(s, i, t.frame(i))
            self.answer(s, {4: [["save"]], 8: [["restore", "control"]]}.get(i, []))
            t.check(s, i + 1, t.frame(i))
        self.assertEqual(self.history(s), [0, 2, 4])
        self.assertEqual(indices(self.trace.calls[-1][0]), [0, 2, 4, 9])

    def test_invalid_ack(self):
        s = self.start()
        s.step(t.frame(), 0)
        with self.assertRaises(ValueError):
            s.ack(0, [((99, 0, 0), [])])
        self.assertTrue(s.status["stopped"])
        self.assertEqual(self.history(s), [])

    def test_late_insert(self):
        for newer_thought in (False, True):
            s = self.start()
            t.check(s, 0, t.frame())
            self.answer(s, owned=[])
            t.check(s, 1, t.frame())
            if newer_thought:
                self.trace.raw = "<|thought_start|>reset<|thought_end|>" + t.EMPTY
            t.check(s, 2, t.frame(1))
            self.answer(s)
            self.trace.raw = t.EMPTY
            t.check(s, 3, t.frame(1))
            t.check(s, 4, t.frame())
            r = t.request(s, after=self.nonce)
            self.answer(
                s,
                owned=[
                    [f["index"], f["digest"], "control", 1]
                    for f in r["frames"]
                    if f["index"] in (1, 2)
                ],
            )
            t.check(s, 5, t.frame())
            self.assertEqual(
                indices(self.trace.calls[-1][0]), [2, 5] if newer_thought else [1, 2, 5]
            )
            s.close()


if __name__ == "__main__":
    unittest.main()
