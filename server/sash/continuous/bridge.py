"""Host-only local transport for the optional Context Backfill callback."""

import re
import threading
import time

from .bank import packed, require
from .channel import publish, read, unpack

CONTRACT = """Optional visual review. Existing safety and freshness requirements apply.
Read the original request and match nonce and ticket. Atomically publish fetch.json
containing nonce, ticket and a unique 32 digit lowercase hexadecimal id. Read only
snapshot.json matching all three. Each refresh replaces the previous evidence.
Use the proof shared by the latest snapshot rows. Review each PNG and RGB digest separately before answering. No implicit coverage
of gaps, future captures, unknowns or visually compatible changes. To assign,
add recovery={"boundary":first_id,"destination":[name,version,exact_prompt],
"frames":[[id,rgb_digest],...],"proof":latest_frame_proof} to the ordinary safe ready nonce.json reply,
using the original nonce as filename stem. Use one push, switch or pop to that
destination, optionally preceded by create for it. Increasing IDs only, up to
eight. Outgoing owned IDs must precede boundary. Uncertain ownership means omit
recovery. If routing is uncertain follow the original pending or veto protocol.
Never send actions or additional text in recovery. No response via this folder."""


class FileBridge:
    """One trusted reviewer per session. Only the background thread does file IO."""

    def __init__(self, session):
        self.s = session
        self.root = session.home / "visual-review"
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(
            target=self.run, name="visual-review", daemon=True
        )

    def __enter__(self):
        require(self.s.recovery is not None and not self.s.closed)
        self.root.mkdir(mode=0o700)
        self.thread.start()
        return self

    def __exit__(self, kind, exc, tb):
        self.stop.set()
        self.thread.join()
        # Only delete the adapter's own fixed filenames.
        for name in (
            "fetch.json",
            "contract.json",
            "snapshot.json",
            ".contract.json.tmp",
            ".snapshot.json.tmp",
        ):
            (self.root / name).unlink(missing_ok=True)
        self.root.rmdir()
        if self.error and not exc:
            raise self.error

    def current(self):
        s = self.s
        job = s.job
        p = s.recovery.review
        if (
            job is None
            or job.done()
            or not p
            or p is not s.snapshot
            or not getattr(p, "nonce", None)
            or p.invalid
            or p.event["final"]
            or p.epoch != s.epoch
            or s.closed
            or s.guard.stopped
            or s.cancel.is_set()
            or not s._available()
            or time.monotonic() >= p.end
            or (s.home / (p.nonce + ".json")).exists()
        ):
            return None
        return p

    def run(self):
        try:
            self.serve()
        except Exception as e:
            self.error = e
        finally:
            for name in ("snapshot.json", "contract.json"):
                (self.root / name).unlink(missing_ok=True)

    def serve(self):
        active = None
        fetch = self.root / "fetch.json"
        contract = self.root / "contract.json"
        snapshot = self.root / "snapshot.json"
        while not self.stop.wait(0.01):
            p = self.current()
            if p is not active:
                snapshot.unlink(missing_ok=True)
                contract.unlink(missing_ok=True)
                active = p
                if p:
                    publish(
                        contract,
                        packed(
                            dict(
                                nonce=p.nonce,
                                ticket=p.event["ticket"],
                                contract=CONTRACT,
                            )
                        ),
                        True,
                    )
            if not fetch.exists():
                continue
            try:
                req = unpack(read(fetch, 4096))
                require(
                    p
                    and type(req) is dict
                    and set(req) == {"nonce", "ticket", "id"}
                    and type(req["id"]) is str
                    and re.fullmatch("[0-9a-f]{32}", req["id"])
                    and req["nonce"] == p.nonce
                    and packed(req["ticket"]) == p.original
                )
                require(p is self.current())
                rows = self.s.recovery.snapshot(req)
                data = packed(dict(**req, frames=rows))
                if p is self.current():
                    publish(snapshot, data, True)
                if p is not self.current():
                    snapshot.unlink(missing_ok=True)
                del rows, data
            except (ValueError, KeyError, TypeError, FileNotFoundError):
                pass
            finally:
                fetch.unlink(missing_ok=True)
