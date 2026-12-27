import io
import tempfile
import unittest

from PIL import Image

from sash.continuous.fsm import rgb
from sash.continuous.review import inspect_suffix

from . import test_fsm as t


class Review(unittest.TestCase):
    def test_refresh(self):
        decoded = []

        def decoder(messages, images, n):
            decoded.append([rgb(Image.open(io.BytesIO(data))) for data, _ in images])
            return t.EMPTY

        with (
            tempfile.TemporaryDirectory() as home,
            t.ContinuousSession(
                home,
                decoder,
                "base",
                safety=t.LocalSafety(t.frame(), t.SCOPE, t.RECT),
                recovery=True,
                review=60,
            ) as s,
        ):
            s.grant()
            t.check(s, 0, t.frame())
            initial = t.request(s)
            t.reply(s, initial, ops=[["create", "b", "second"]])
            s.job.result(2)
            t.check(s, 1, t.frame())
            t.check(s, 2, t.frame(2))
            r = t.request(s, after=initial["nonce"])
            destination = ["b", 1, "second"]
            matches = lambda im: 52 <= im.getpixel((0, 0))[0] <= 58
            read = s.recovery.snapshot
            early = inspect_suffix(read, r, destination, matches)
            assert [i for i, _ in early["frames"]] == [2]
            t.check(s, 3, t.frame(8))
            t.check(s, 4, t.frame(2))
            assert not s.job.done()
            latest = inspect_suffix(read, r, destination, matches)
            assert [i for i, _ in latest["frames"]] == [2, 3, 4]
            # Frame 5 arrives while the reviewer finishes and has no attestation.
            t.check(s, 5, t.frame(9))
            t.reply(s, r, ops=[["push", "b"]], background=t.RECT, recovery=latest)
            s.job.result(2)
            t.check(s, 6, t.frame(2))
            assert decoded[-1] == [rgb(t.frame(8)), rgb(t.frame(2))]
            assert s.recovery.last == (3,)
