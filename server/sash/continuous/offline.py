"""One offline attempt. Local subprocess supervisor, explicit delivery acknowledgement."""

import base64
import hashlib
import io
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from PIL import Image

from . import cold as server
from .bank import Bank, clean, name, packed, require
from .channel import publish, read, record, unpack
from .guard import EMPTY, Guard, background, equivalent, scope, slices

clock = time.monotonic
ROOT = Path(__file__).resolve().parent


class Session:
    def __init__(self, directory, decoder, instruction="", review=3, timeout=30):
        self.home = Path(directory).absolute()
        self.home.mkdir(mode=0o700, exist_ok=True)
        info = self.home.lstat()
        require(
            not self.home.is_symlink()
            and info.st_uid == os.getuid()
            and info.st_mode & 0o077 == 0
            and not any(self.home.iterdir())
        )
        require(0.1 <= review <= 60 and 0.1 <= timeout <= 300)
        self.timeout = timeout
        self.instruction = clean(instruction)
        self.decoder = decoder
        self.guard = Guard()
        self.bank = Bank(secrets.token_hex(16))
        self.lock = threading.Lock()
        self.raw = EMPTY
        self.final_review = "none"
        self.coaching = None
        self.reobserve = False
        self.reference = None
        self.expires = 0
        self.rects = []
        self.checked = False
        self.approved = False
        self.reason = "initial hold"
        self.reviews = self.deterministic = self.transferred = self.blank = 0
        self.procedures = {}
        self.pending = None
        self.prior = []
        self.previous = None
        self.final = False
        self.imported = False
        self.closed = False
        self.progress = clock()
        self.last_index = -1
        (self.home / "audit").mkdir(mode=0o700)
        self.log(
            "person",
            "start",
            dict(
                session=self.bank.session,
                instruction=instruction,
                review=review,
                timeout=timeout,
                transferred=0,
            ),
        )
        self._launch(review)

    def _launch(self, review):
        code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from sash.continuous import supervisor; supervisor.main()"
        self.process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                code,
                str(ROOT.parents[1]),
                str(self.home),
                str(review),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={"CUDA_VISIBLE_DEVICES": "", "PATH": "/usr/bin:/bin"},
        )

    def log(self, *args):
        record(self.home, *args)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self.hold()
        finally:
            self.process.kill()
            self.process.wait()
            self.process.stdin.close()
            self.process.stdout.close()

    def grant(self):
        self.guard.grant(clock())
        self.progress = clock()
        self.log("person", "grant", self.guard.deadline)

    def stop(self, why, source="screen"):
        self.guard.stopped = True
        self.reason = why
        self.log(source, "latch", why)

    def hold(self):
        self.stop("operator hold", "person")

    @property
    def status(self):
        now = clock()
        if (
            self.guard.deadline
            and not self.guard.stopped
            and now >= self.guard.deadline
        ):
            self.stop("deadline")
        return dict(
            stopped=self.guard.stopped or self.final,
            reason=self.reason,
            reviews=self.reviews,
            deterministic=self.deterministic,
            remaining=max(0, (self.guard.deadline or 0) - now),
            stack=self.bank.stack[:],
            transferred=self.transferred,
            final_review=self.final_review,
        )

    def preflight(self, index, newest_pil_rgb_image):
        if self.guard.stopped or self.final or not self.guard.armed(clock()):
            return "stop"
        try:
            require(self.pending and index == self.pending[0] and not self.checked)
            self.checked = True
            if self.raw != EMPTY:
                im = newest_pil_rgb_image
                ok = (
                    isinstance(im, Image.Image)
                    and im.mode == "RGB"
                    and im.size == (1280, 720)
                    and equivalent(self.reference, im, self.rects)
                )
                self.log(
                    "screen",
                    "preflight",
                    [
                        index,
                        hashlib.sha256(im.tobytes()).hexdigest() if ok else None,
                        ok,
                    ],
                )
                self.approved = ok
            if self.valid(index):
                return "allow"
            self.approved = False
            self.guard.reset()
            self.reobserve = True
            self.log("screen", "reobserve", index)
            return "stop" if self.guard.stopped else "reobserve"
        except Exception:
            self.stop("bad preflight")
            return "stop"

    def _available(self):
        return self.process.poll() is None

    def valid(self, index):
        return bool(
            self.pending
            and self.approved
            and self.bound == self.bank.ticket()
            and self.pending[0] == index
            and not self.final
            and clock() < self.pending[2]
            and self.guard.armed(clock())
            and self._available()
        )

    def ack(self, index, batch):
        try:
            require(
                self.pending
                and index == self.pending[0]
                and type(batch) is list
                and len(batch) <= 6
            )
            require(
                packed(batch) in (self.pending[1][len(batch)], packed(slices(EMPTY)))
            )
            require(
                not any(any(m) or k for m, k in batch)
                or (self.checked and self.approved)
            )
            self.prior = unpack(packed(batch))
            self.log("screen", "applied", [index, self.prior])
            self.pending = None
        except Exception:
            self.stop("invalid acknowledgement")
            raise

    def export_memory(self, path):
        data = packed(dict(format=1, procedures=self.procedures))
        publish(Path(path), data)
        digest = hashlib.sha256(data).hexdigest()
        self.log("person", "export", [len(self.procedures), digest])
        return digest

    def import_memory(self, path, digest):
        require(
            not self.imported
            and self.guard.deadline is None
            and self.last_index < 0
            and not self.guard.stopped
        )
        data = read(path, 200000)
        require(hashlib.sha256(data).hexdigest() == digest)
        obj = unpack(data)
        require(
            set(obj) == {"format", "procedures"}
            and obj["format"] == 1
            and data == packed(obj)
        )
        entries = obj["procedures"]
        require(type(entries) is dict and len(entries) <= 10)
        for k, v in entries.items():
            name(k)
            require(
                set(v) == {"procedure", "proof"}
                and clean(v["procedure"]).strip()
                and len(bytes.fromhex(v["proof"])) == 32
            )
        self.imported = True
        self.procedures = entries
        self.transferred = len(entries)
        self.log("person", "import", [self.transferred, digest])

    def review(self, event):
        self.log("screen", "observation", event)
        pipe = self.process
        pipe.stdin.write(packed(event) + b"\n")
        pipe.stdin.flush()
        import select

        end = min(self.guard.deadline, clock() + self.timeout + 1)
        while not select.select([pipe.stdout], [], [], 0.03)[0]:
            require(not self.guard.stopped and clock() < end)
        result = unpack(pipe.stdout.readline(65536))
        if result["mode"] == "reasoning":
            self.reviews += 1
        else:
            self.deterministic += 1
        if "error" in result:
            self.stop(result["error"], "model")
            return None
        require(packed(result["ticket"]) == packed(event["ticket"]))
        scope(result["scope"])
        return result

    def _observe(self, body, start, final):
        system, user, n = server.request(body)
        i = user["observation_index"]
        self.bank.observe(i, start)
        text, (raw, _) = server._parse_user_content(user["content"])
        im = Image.open(io.BytesIO(raw))
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        changed = self.previous is not None and digest != self.previous
        frame = dict(
            index=i,
            image=next(
                p["image_url"]["url"]
                for p in user["content"]
                if p["type"] == "image_url"
            ),
            digest=digest,
            prior=self.prior,
            changed=changed,
        )
        if changed and any(any(m) or k for m, k in self.prior):
            self.progress = clock()
        self.previous = digest
        h = self.bank.history()
        event = dict(
            reobserve=self.reobserve,
            frame=frame,
            ticket=self.bank.ticket(),
            instruction=[system, text],
            procedures=self.procedures,
            profiles={
                k: [v["version"], v["prompt"]] for k, v in self.bank.contexts.items()
            },
            history=[m["content"] for m in h.messages if m["role"] == "assistant"],
            timeout=min(self.timeout, self.guard.deadline - clock()),
            final=final,
        )
        return event, im

    def evaluate(self, body, start, final):
        event, im = self._observe(body, start, final)
        i, digest = event["frame"]["index"], event["frame"]["digest"]
        result = self.review(event)
        if result is None or self.guard.stopped:
            return EMPTY
        require(clock() < self.guard.deadline)
        self.reobserve = False
        self.rects = background(result["background"])
        self.expires = result["expires"]
        if result["mode"] == "reasoning":
            self.reference = im
            self.cert = digest
        require(
            result["cert"] == self.cert and equivalent(self.reference, im, self.rects)
        )
        ops = result["ops"]
        if (
            self.coaching
            and result["mode"] == "deterministic"
            and not ops
            and self.coaching[:2] == (self.cert, self.bank.stack)
        ):
            ops = [["hint", self.coaching[2]]]
        self.coaching = None
        ready = result["state"] == "ready" and not final
        old = self.bank.ticket()
        self.bank.apply(
            result["ticket"],
            ops + [["continue" if ready else "hold"]],
            clock(),
            self.timeout + 1,
        )
        if old["stack"] != self.bank.stack or any(
            op[0] in ("update", "restore") for op in ops
        ):
            self.guard.reset()
        if result["procedure"]:
            k, v = result["procedure"]
            require(k in self.procedures or len(self.procedures) < 10)
            self.procedures[k] = v
            self.progress = clock()
        if final or result["state"] == "terminal":
            if final:
                self.final_review = "verified" if result["procedure"] else "declined"
            self.stop("terminal", "model")
            return EMPTY
        if clock() - self.progress > 60:
            self.stop("no verified progress")
            return EMPTY
        if not ready or clock() - start > 1:
            self.guard.reset()
            if ready and self.bank.hint:
                self.coaching = (self.cert, self.bank.stack[:], self.bank.hint)
            self.reason = "pending or stale review"
            return EMPTY
        require(self.guard.armed(clock()))
        reply = self.bank.turn(body, self.decoder)
        self.log("model", "proposal", [i, reply])
        output = self.guard.filter(reply, result["scope"], self.cert, start, clock())
        self.reason = self.guard.reason
        return output

    def chat_completions(self, body):
        """Client compatibility. Same interlocks and acknowledgement as step()."""
        try:
            system, user, n = server.request(body)
            text, (encoded, _) = server._parse_user_content(user["content"])
            require(system == self.instruction)
            with Image.open(io.BytesIO(encoded)) as im:
                self._step(im, user["observation_index"], False, text, n)
            raw = self.raw if self.guard.armed(clock()) else EMPTY
            return dict(
                object="chat.completion",
                model=body.get("model", "lumine"),
                choices=[
                    dict(
                        index=0,
                        message=dict(role="assistant", content=raw),
                        finish_reason="stop",
                    )
                ],
            )
        except Exception:
            self.stop("client request rejected", "person")
            raise

    def step(self, image, index):
        return self._step(image, index, False)

    def finish(self, image, index):
        self.final_review = "failed"
        self._step(image, index, True)
        return len(self.procedures)

    def _step(self, image, index, final, text="", n=512):
        start = clock()
        if not self.lock.acquire(False):
            self.stop("overlap")
            return slices(EMPTY)
        output = EMPTY
        try:
            require(
                not self.final
                and self.pending is None
                and type(index) is int
                and self.last_index < index < 2**53
            )
            self.last_index = index
            self.final = final
            if self.guard.armed(start):
                try:
                    require(
                        isinstance(image, Image.Image)
                        and image.mode == "RGB"
                        and image.size == (1280, 720)
                    )
                    require(any(lo != hi for lo, hi in image.getextrema()))
                    buf = io.BytesIO()
                    image.save(buf, "PNG", compress_level=1)
                    url = (
                        "data:image/png;base64,"
                        + base64.b64encode(buf.getvalue()).decode()
                    )
                except Exception:
                    self.blank += 1
                    self.guard.reset()
                    self.reason = "blank or corrupt"
                    if self.blank >= 5 or final:
                        self.stop(self.reason)
                else:
                    self.blank = 0
                    parts = [dict(type="image_url", image_url=dict(url=url))]
                    if text:
                        parts.append(dict(type="text", text=text))
                    body = dict(
                        max_tokens=n,
                        messages=[
                            dict(role="system", content=self.instruction),
                            dict(role="user", observation_index=index, content=parts),
                        ],
                    )
                    response = server.chat_completions(
                        body, lambda *_: self.evaluate(body, start, final)
                    )
                    output = response["choices"][0]["message"]["content"]
            elif self.guard.deadline and not self.guard.stopped:
                self.stop("deadline")
        except Exception as exc:
            self.stop(type(exc).__name__ + " at " + str(exc.__traceback__.tb_lineno))
        try:
            self.log("screen", "delivery", [index, self.reason, output])
            return self.deliver(index, output, start, final)
        finally:
            self.lock.release()

    def deliver(self, index, output, start, final):
        if (
            final
            or not self.guard.armed(clock())
            or clock() - start > 1
            or not self._available()
        ):
            output = EMPTY
        if output != EMPTY and min(self.expires, start + 1) - clock() < 0.21:
            output = EMPTY
            self.reason = "expired before delivery"
            self.log("screen", "refusal", self.reason)
        self.raw = output
        self.bound = self.bank.ticket()
        self.checked = False
        self.approved = output == EMPTY
        batch = slices(output)
        if not final:
            self.pending = (
                index,
                [packed(batch[:k]) for k in range(7)],
                clock() + 0.45
                if output == EMPTY
                else min(clock() + 0.45, start + 1, self.expires),
            )
        return batch
