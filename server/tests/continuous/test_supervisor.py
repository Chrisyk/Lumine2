import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

from sash.continuous.offline import Session

from . import test_fsm as t


class Supervisor(unittest.TestCase):
    def test_process_exchange(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            Session(directory, t.Trace(), "base", timeout=4) as session,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            session.grant()
            frame = t.frame()
            result = pool.submit(session.step, frame, 0)
            req = t.request(session)
            self.assertIn("nonce", req["contract"])
            t.reply(
                session, req, ops=[["create", "other", "second"], ["push", "other"]]
            )
            batch = result.result(timeout=5)
            self.assertEqual(session.bank.stack, ["control", "other"])
            self.assertEqual(session.preflight(0, frame), "allow")
            session.ack(0, batch)
            self.assertFalse(session.status["stopped"])
