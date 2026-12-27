import io
import pathlib
import subprocess
import sys
import time
import unittest

from PIL import Image

from sash.continuous.bridge import FileBridge
from sash.continuous.fsm import rgb

from . import test_fsm as t

HERE = pathlib.Path(__file__).resolve().parent


def until(check):
    end = time.monotonic() + 2
    while not check():
        if time.monotonic() > end:
            raise TimeoutError
        time.sleep(0.005)


class Transport(unittest.TestCase):
    start = t.Tests.start

    def test_default(self):
        s = self.start()
        t.check(s, 0, t.frame())
        t.request(s)
        self.assertFalse((s.home / "visual-review").exists())
        with self.assertRaises(ValueError), FileBridge(s):
            pass
        self.assertFalse((s.home / "visual-review").exists())

    def test_files(self):
        for mode in ("good", "unseen", "stale"):
            with self.subTest(mode=mode):
                s = self.start(recovery=True, timeout=10)
                seen = []

                def decode(msg, images, n):
                    seen.append([rgb(Image.open(io.BytesIO(raw))) for raw, _ in images])
                    return t.EMPTY

                s.decoder = decode

                def reader(action):
                    subprocess.run(
                        [
                            sys.executable,
                            "-IB",
                            str(HERE / "file_only.py"),
                            str(s.home),
                            action,
                        ],
                        check=True,
                        timeout=5,
                    )

                with FileBridge(s) as b:
                    self.assertEqual(b.root.stat().st_mode & 0o077, 0)
                    t.check(s, 0, t.frame())
                    old = t.request(s)
                    t.reply(s, old, ops=[["create", "b", "second"]])
                    s.job.result(2)
                    t.check(s, 1, t.frame())
                    t.check(s, 2, t.frame(2))
                    t.request(s, after=old["nonce"])
                    fetch = b.root / "fetch.json"
                    t.publish(
                        fetch,
                        t.packed(
                            dict(nonce=old["nonce"], ticket=old["ticket"], id="0" * 32)
                        ),
                    )
                    until(lambda: not fetch.exists())
                    self.assertFalse((b.root / "snapshot.json").exists())
                    reader("probe")
                    self.assertEqual(
                        (b.root / "snapshot.json").stat().st_mode & 0o077, 0
                    )
                    t.check(s, 3, t.frame(8))
                    self.assertFalse(s.job.done())
                    commit = 4
                    if mode == "unseen":
                        with subprocess.Popen(
                            [
                                sys.executable,
                                "-IB",
                                str(HERE / "file_only.py"),
                                str(s.home),
                                mode,
                            ]
                        ) as proc:
                            until(lambda: (s.home / "ready").exists())
                            t.check(s, 4, t.frame(2))
                            assert s.recovery.recent[-1].index == 4 and not s.job.done()
                            t.publish(s.home / "release", b"{}")
                            self.assertEqual(proc.wait(timeout=4), 0)
                        commit = 5
                    else:
                        reader(mode)
                    s.job.result(2)
                    until(lambda: not (b.root / "snapshot.json").exists())
                    if mode == "stale":
                        s.snapshot.end = 0
                    t.check(s, commit, t.frame(2))
                    self.assertEqual(s.discarded, int(mode != "good"))
                    self.assertEqual(
                        seen[-1],
                        ([rgb(t.frame(8))] if mode == "good" else [])
                        + [rgb(t.frame(2))],
                    )
                    print(
                        mode,
                        "commit",
                        s.bank.stack[-1],
                        "decoder",
                        seen[-1],
                        flush=True,
                    )
                self.assertFalse(b.root.exists())
                s.close()


if __name__ == "__main__":
    unittest.main()
