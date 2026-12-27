import io
import threading
import unittest

from PIL import Image

from sash.continuous.cold import _decode_image
from sash.continuous.fsm import rgb

from . import test_fsm as t

OPS = [["create", "b", "second"], ["push", "b"]]


def claim(rows, ids):
    return dict(
        proof=rows[0]["proof"],
        boundary=ids[0],
        destination=["b", 1, "second"],
        frames=[[i, next(c["digest"] for c in rows if c["index"] == i)] for i in ids],
    )


class Recovery(unittest.TestCase):
    start = t.Tests.start

    def session(self, **kw):
        s = self.start(recovery=True, **kw)
        self.inputs = []

        def decode(msg, images, n):
            flat = [
                _decode_image(b["image_url"]["url"])
                for m in msg
                if m["role"] == "user"
                for b in m["content"]
                if b["type"] == "image_url"
            ]
            self.assertEqual(flat, images)
            self.inputs.append(
                ([rgb(Image.open(io.BytesIO(raw))) for raw, _ in images], msg)
            )
            return t.MOVE

        s.decoder = decode
        return s

    def send(self, s, r, ids, **kw):
        a = claim(s.recovery.snapshot(r), ids)
        t.reply(s, r, ops=OPS, recovery=a, background=t.RECT, **kw)
        s.job.result(2)

    def test_native_suffix(self):
        a = t.frame()
        cue = Image.new("RGB", (1280, 720), "navy")
        cue.paste("yellow", (10, 20, 410, 400))
        neutral = t.frame(10)
        s = self.session()
        s.safety = t.LocalSafety([a, cue, neutral], t.SCOPE)
        t.check(s, 0, a)
        r = t.request(s)
        t.reply(s, r, ops=[["create", "b", "second"]])
        s.job.result(2)
        t.check(s, 1, a)
        t.check(s, 2, a)
        t.check(s, 3, cue)
        stale = t.request(s, after=r["nonce"])
        t.reply(s, stale)
        s.job.result(2)
        t.check(s, 4, neutral)
        r = t.request(s, after=stale["nonce"])
        self.assertEqual(s.discarded, 1)
        self.assertEqual([f["index"] for f in r["frames"]][-2:], [3, 4])
        a = claim(s.recovery.snapshot(r), [3, 4])
        for i in range(5, 8):
            t.check(s, i, neutral)
        t.reply(s, r, ops=[["push", "b"]], recovery=a)
        s.job.result(2)
        for i in (8, 9):
            t.check(s, i, neutral)
            self.assertEqual(s.recovery.last, (3,))
            self.assertEqual(self.inputs[-1][0], [rgb(cue), rgb(neutral)])
            self.assertEqual(
                [m["role"] for m in self.inputs[-1][1]], ["system", "user"]
            )
        self.assertEqual(s.bank.history().messages, [])

    def test_unknown_tail_and_return(self):
        s = self.session()
        t.check(s, 0, t.frame())
        r = t.request(s)
        t.check(s, 1, t.frame(8))
        a = claim(s.recovery.snapshot(r), [0, 1])
        for i in (2, 3):
            t.check(s, i, t.frame(9 if i == 2 else 0))
        t.reply(
            s,
            r,
            ops=OPS,
            recovery=a,
            background=t.RECT,
            rules=[dict(when=[["index", 5]], op=["pop", "control"], **{"from": "b"})],
        )
        s.job.result(2)
        t.check(s, 4, t.frame())
        self.assertEqual(self.inputs[-1][0], [rgb(t.frame(8)), rgb(t.frame())])
        t.check(s, 5, t.frame())
        self.assertEqual(s.bank.stack, ["control"])
        self.assertEqual(s.recovery.last, ())

    def test_reject_bad_claim(self):
        for fault in (
            "digest",
            "order",
            "duplicate",
            "boundary",
            "version",
            "prompt",
            "nonce",
            "ticket",
            "unseen",
            "wrong",
            "late",
            "instruction",
            "overlap",
        ):
            with self.subTest(fault=fault):
                s = self.session()
                t.check(s, 0, t.frame())
                r = t.request(s)
                rows = s.recovery.snapshot(r)
                t.check(s, 1, t.frame(8))
                a = claim(
                    rows if fault == "unseen" else s.recovery.snapshot(r),
                    [0] if fault == "unseen" else [0, 1],
                )
                kw = {}
                if fault == "digest":
                    a["frames"][0][1] = "0" * 64
                if fault == "order":
                    a["frames"].reverse()
                if fault == "duplicate":
                    a["frames"].append(a["frames"][-1])
                if fault == "boundary":
                    a["boundary"] = 1
                if fault == "version":
                    a["destination"][1] = 2
                if fault == "prompt":
                    a["destination"][2] = "wrong"
                if fault == "nonce":
                    kw["nonce"] = "wrong"
                if fault == "ticket":
                    kw["ticket"] = dict(r["ticket"], epoch=1)
                if fault == "unseen":
                    a["frames"].append([1, rgb(t.frame(8))])
                if fault == "wrong":
                    a["destination"][0] = "a"
                if fault == "instruction":
                    s.instruction = "changed"
                if fault == "overlap":
                    kw["owned"] = [[0, rgb(t.frame()), "control", 1]]
                t.reply(s, r, ops=OPS, recovery=a, background=t.RECT, **kw)
                try:
                    s.job.result(2)
                except ValueError:
                    pass
                if fault == "late":
                    s.snapshot.end = 0
                t.check(s, 2, t.frame())
                self.assertEqual(s.discarded, 1)
                self.assertEqual(s.bank.stack, ["control"])
                self.assertEqual(s.recovery.last, ())
                s.close()

    def test_overflow(self):
        s = self.session()
        t.check(s, 0, t.frame())
        r = t.request(s)
        a = claim(s.recovery.snapshot(r), [0])
        for i in range(1, 10):
            t.check(s, i, t.frame())
        self.assertEqual([f.index for f in s.recovery.recent], list(range(2, 10)))
        self.assertEqual(s.recovery.evicted, 2)
        t.reply(s, r, ops=OPS, recovery=a)
        s.job.result(2)
        t.check(s, 10, t.frame())
        self.assertEqual(s.discarded, 1)

    def test_ack(self):
        for bad in ("partial", "wrong", "preflight", "blank"):
            s = self.session()
            t.check(s, 0, t.frame())
            im = t.frame()
            b = s.step(im, 1)
            if bad == "preflight":
                self.assertEqual(s.preflight(1, t.frame(30)), "reobserve")
                s.ack(1, [])
            else:
                s.preflight(1, im)
                if bad == "wrong":
                    with self.assertRaises(ValueError):
                        s.ack(1, [("x", [])])
                else:
                    s.ack(1, b[:2])
            self.assertNotIn(1, [c.index for c in s.recovery.recent])
            if bad == "blank":
                blank = Image.new("RGB", (1280, 720))
                t.check(s, 2, blank)
                self.assertFalse(s.recovery.recent)
            s.close()

    def test_concurrent(self):
        s = self.session()
        t.check(s, 0, t.frame())
        r = t.request(s)
        t.check(s, 1, t.frame(4))
        original = s.decoder

        def decode(*args):
            thread = threading.Thread(target=self.send, args=(s, r, [0, 1]))
            thread.start()
            thread.join(2)
            self.assertTrue(s.job.done())
            self.assertEqual(s.bank.stack, ["control"])
            return original(*args)

        s.decoder = decode
        t.check(s, 2, t.frame(5))
        s.decoder = original
        t.check(s, 3, t.frame())
        self.assertEqual(s.recovery.last, (1,))

    def test_aba_stale(self):
        s = self.session()
        t.check(s, 0, t.frame())
        r = t.request(s)
        t.check(s, 1, t.frame(8))
        t.reply(s, r, recovery=claim(s.recovery.snapshot(r), [0]), ops=OPS)
        s.job.result(2)
        t.check(s, 2, t.frame())
        self.assertEqual(s.discarded, 1)

    def test_budget(self):
        s = self.session()
        for i in range(4):
            t.check(s, i, t.frame(i))
        self.send(s, t.request(s), [0, 1, 2, 3])
        t.check(s, 4, t.frame())
        self.assertEqual(s.recovery.last, (2, 3))
        self.assertEqual(s.recovery.skipped, 1)
        decode = s.decoder

        def limited(m, images, n):
            if len(images) > 1:
                raise ValueError("cold prefix capacity")
            return decode(m, images, n)

        s.decoder = limited
        t.check(s, 5, t.frame())
        self.assertEqual(s.recovery.fallbacks, 1)
        s.decoder = decode
        for i in range(6, 9):
            t.check(s, i, t.frame())
        self.assertEqual(s.recovery.last, ())


if __name__ == "__main__":
    unittest.main()
