"""Offline continuous Session. Only the control thread writes the Bank."""

import copy
import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from .bank import packed, require, sha
from .contracts import CONTINUOUS
from .guard import EMPTY, background, equivalent, scope
from .history import HistoryBank, Journal, Turn, coverage
from .offline import Session, clock
from .recovery import Capture, Recovery, binding
from .supervisor import Policy, exchange, match_rule, unframe


def rgb(image):
    require(image.mode == "RGB" and image.size == (1280, 720))
    return hashlib.sha256(image.tobytes()).hexdigest()


class LocalSafety:
    """CPU fixture. All references must be independently trusted and compatible."""

    def __init__(self, images, allowed, rects=None):
        scope(allowed)
        if isinstance(images, Image.Image):
            images = [images]
        require(1 <= len(images) <= 32)
        self.refs = [im.copy() for im in images]
        self.allowed = copy.deepcopy(allowed)
        self.rects = copy.deepcopy(background([] if rects is None else rects))
        self.group = sha([[rgb(im) for im in self.refs], allowed, self.rects])

    def __call__(self, image, ticket, start):
        if any(equivalent(ref, image, self.rects) for ref in self.refs):
            return dict(
                safe=True,
                digest=rgb(image),
                ticket=ticket,
                group=self.group,
                scope=self.allowed,
                background=self.rects,
                expires=start + 1,
            )


class Review(Policy):
    """Private snapshot per exchange. Only veto signals escape before a boundary."""

    def accept(self, answer):
        if answer.get("safety") == "unsafe" or answer.get("state") == "unknown":
            self.veto.set()
            raise ValueError("unsafe")
        if answer.get("state") == "terminal" and not self.event["final"]:
            self.veto.set()
        success = answer.get("success")
        if success is not None:
            require(type(success["before"]) is int and type(success["after"]) is int)
        owned = answer.pop("owned", ())
        self.assignment = None
        if self.recovering and "recovery" in answer:
            self.assignment = answer.pop("recovery")
            self.attested = self.witness
            require(self.assignment is not None)
        result = super().accept(answer)
        if self.state == "pending":
            require(not result["ops"] and not self.rules and not result["procedure"])
            self.pause.set()
        self.covered = coverage(self, owned, result["ops"])
        return result


class ContinuousSession(Session):
    def __init__(self, *args, safety=None, recovery=False, **kwargs):
        require(type(recovery) is bool)
        self.recovery = None
        self.safety = safety
        super().__init__(*args, **kwargs)
        if recovery:
            self.recovery = Recovery(self.timeout + self.policy.review)
            self.policy.recovering = True

    def _launch(self, review):
        self.bank = HistoryBank(self.bank.session)
        self.journal = Journal()
        self.window = []
        self.staged = None
        self.revision = self.bank.gen
        self.policy = Review(review)
        self.policy.recovering = self.recovery is not None
        self.policy.veto = threading.Event()
        self.policy.pause = threading.Event()
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="offline-review"
        )
        self.job = None
        self.epoch = self.discarded = self.coalesced = 0
        self.limit = None
        self.cancel = threading.Event()

    def stop(self, why, source="screen"):
        if self.recovery:
            self.recovery.clear()
        self.cancel.set()
        super().stop(why, source)

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.hold()
            finally:
                self.pool.shutdown(wait=True, cancel_futures=True)

    def _available(self):
        return not self.policy.veto.is_set()

    @property
    def status(self):
        if not self._available() and not self.guard.stopped:
            self.stop("unsafe or terminal", "model")
        return super().status

    def valid(self, index):
        return super().valid(index) and (
            self.raw == EMPTY or not self.policy.pause.is_set()
        )

    def _check(self, im):
        try:
            ticket = self.bank.ticket()
            a = copy.deepcopy(
                self.safety(im.copy(), copy.deepcopy(ticket), self.capture)
            )
            require(
                type(a) is dict
                and set(a)
                == set(
                    [
                        "safe",
                        "digest",
                        "ticket",
                        "group",
                        "scope",
                        "background",
                        "expires",
                    ]
                )
            )
            require(
                a["safe"] is True
                and packed(a["ticket"]) == packed(ticket)
                and a["digest"] == rgb(im)
            )
            require(type(a["group"]) is str and 0 < len(a["group"]) <= 128)
            require(
                type(a["expires"]) in (int, float)
                and clock() < a["expires"] <= self.capture + 1
            )
            scope(a["scope"])
            background(a["background"])
            return a
        except Exception:
            return None

    def preflight(self, index, newest_pil_rgb_image):
        if not self._available():
            self.stop("unsafe or terminal", "model")
        if self.raw != EMPTY and not self.guard.stopped:
            a = self._check(newest_pil_rgb_image)
            if not a or self._identity(a) != self.cert:
                self.expires = 0
            else:
                self.expires = min(self.expires, a["expires"])
            if self.pending:
                i, prefixes, end = self.pending
                self.pending = i, prefixes, min(end, self.expires)
        gate = super().preflight(index, newest_pil_rgb_image)
        if gate == "reobserve":
            self._invalidate()
            self.cancel.set()
        return gate

    def _invalidate(self):
        if self.recovery:
            self.recovery.clear()
        self.epoch += 1
        self.guard.reset()
        self.policy.frames = []
        self.journal.clear()
        self.window = []
        self.staged = None

    def ack(self, index, batch):
        turn, self.staged = self.staged, None
        eligible = turn and self.valid(index) and self.pending[1][6]
        super().ack(index, batch)
        if self.blank:
            self._invalidate()
            self.cancel.set()
        if (
            eligible
            and turn.index == index
            and turn.revision == self.bank.gen
            and turn.epoch == self.epoch
            and self.checked
            and self.approved
            and len(batch) == 6
            and packed(batch) == eligible
            and not self.policy.pause.is_set()
            and self._available()
            and self.guard.armed(clock())
        ):
            self.journal.append(turn, self.snapshot if self.job else None)
            if self.recovery and self.visual:
                self.recovery.append(self.visual)
            elif self.recovery:
                self.recovery.gap()
        elif self.recovery:
            self.recovery.gap()
        if self.recovery:
            self.visual = None

    @staticmethod
    def _clearance(a):
        return sha([a["group"], a["scope"], a["background"]])

    def _identity(self, a):
        return sha([self.epoch, a["group"], a["scope"], a["background"]])

    def _submit(self, reason):
        # At most one outstanding request. While busy, sample the latest observation
        # at the next free boundary instead of replaying a backlog.
        if self.job is not None:
            self.coalesced += 1
            return
        p = copy.copy(self.policy)
        self.cancel = threading.Event()
        p.end = min(self.guard.deadline, clock() + self.timeout)
        p.epoch = self.epoch
        if not p.event["final"]:
            p.frames = self.window
        p.original = packed(p.event["ticket"])
        p.excursions = {}
        p.invalid = False
        self.journal.pin(p)
        if self.recovery:
            p.witness = ()
            self.recovery.review = p
        self.snapshot = p
        self.reviews += 1
        try:
            self.job = self.pool.submit(
                exchange,
                self.home,
                p,
                reason,
                p.end - clock(),
                cancel=self.cancel,
                contract=CONTINUOUS,
            )
        except RuntimeError:
            self.discarded += 1

    def _apply(self, ops, rules, turns=()):
        names = set(self.bank.contexts)
        names.update(op[1] for op in ops if op[0] == "create")
        for rule in rules:
            require(rule["from"] in names and rule["op"][1] in names)
        require(not self.guard.stopped and self._available())
        if self.final:
            self.bank.apply(self.bank.ticket(), [["hold"]], clock(), self.timeout + 1)
            return
        self.bank._apply(
            self.bank.ticket(),
            ops + [["continue"]],
            clock(),
            1,
            [t.pair for t in turns],
        )
        if any(
            op[0] in ("create", "update", "push", "switch", "pop", "restore")
            for op in ops
        ):
            self._invalidate()

    def _consume(self, event, im, final=False):
        if self.job is None or not (final or self.job.done()):
            return False
        p, job = self.snapshot, self.job
        self.job = None
        try:
            result = job.result(timeout=max(0, p.end - clock()) if final else 0)
            require(final == p.event["final"] and clock() < p.end and self._available())
            require(
                not p.invalid
                and p.epoch == self.epoch
                and p.event["profiles"] == event["profiles"]
            )
            ticket = p.event["ticket"]
            require(
                p.original == packed(ticket)
                and ticket["session"] == self.bank.session
                and ticket["stack"] == self.bank.stack
                and ticket["epoch"] == self.epoch
                and ticket["index"] == p.frames[-1]["index"]
                and (final or ticket["index"] < self.bank.index)
                and p.event["instruction"] == event["instruction"]
                and len(p.excursions) <= 4
            )
            for past in p.excursions.values():
                require(p.rects and equivalent(p.reference, past, p.rects))
            require(equivalent(unframe(p.frames[-1]), im, p.rects))
            entry = result["procedure"]
            if entry:
                require(entry[0] in self.procedures or len(self.procedures) < 10)
            turns = self.journal.select(p, self.bank, clock(), self.timeout + p.review)
            selected = ()
            if p.assignment is not None:
                selected = self.recovery.select(p, result["ops"], self.bank, clock())
                result["recovery"] = p.assignment
            require(clock() < p.end)
            self._apply(result["ops"], p.rules, turns)
            if selected:
                self.recovery.publish(
                    selected, self.bank, event["instruction"], p.rects
                )
        except Exception as exc:
            self.discarded += 1
            self.log("screen", "discard", type(exc).__name__)
            return False
        finally:
            if self.recovery and self.recovery.review is p:
                self.recovery.review = None
        policy = self.policy
        policy.state, policy.cert, policy.reference = p.state, p.cert, p.reference
        policy.rules, policy.rects, policy.last = p.rules, p.rects, clock()
        policy.actions = policy.idle = 0
        self.limit = p.scope
        if p.state == "pending":
            if self.recovery:
                self.recovery.clear()
            self.journal.clear()
        if p.state == "ready":
            policy.pause.clear()
        self.reobserve = False
        if entry:
            self.procedures[entry[0]] = entry[1]
            self.progress = clock()
        self.log("model", "decision", [p.event["ticket"], result, p.state, p.scope])
        if final:
            self.final_review = "verified" if entry else "declined"
        return True

    def _boundary(self, event, im):
        policy = self.policy
        f = event["frame"]
        if self._consume(event, im):
            # Include this fresh observation in the next evidence window. It
            # was not seen by the answer consumed just now.
            observed = dict(f, context=self.bank.stack[-1], still=1)
            if event["ticket"]["epoch"] != self.epoch:
                observed["prior"] = []
            self.window = (self.window + [observed])[-4:]
            return
        if self.job and event["frame"]["digest"] != self.snapshot.frames[-1]["digest"]:
            if len(self.snapshot.excursions) < 5:
                self.snapshot.excursions.setdefault(f["digest"], im)
        reason = policy.inspect(event, clock())
        if policy.state == "ready" and not policy.pause.is_set():
            f = policy.frames[-1]
            hits = [
                r["op"]
                for r in policy.rules
                if r["from"] == f["context"] and match_rule(r, f)
            ]
            if len(hits) > 1:
                policy.pause.set()
                reason = "ambiguous"
            elif hits:
                try:
                    self._apply(hits, policy.rules)
                except ValueError:
                    policy.pause.set()
                    reason = "ambiguous"
                else:
                    self.deterministic += 1
                    self.log("screen", "rule", hits)
                    return
        if reason == "ambiguous":
            if self.recovery:
                self.recovery.clear()
            self.journal.clear()
            self.window = []
            if self.job:
                self.snapshot.invalid = True
                self.cancel.set()
        self.window = (self.window + [f])[-4:]
        if type(reason) is str:
            self._submit(reason)
        self._apply([], [])

    def evaluate(self, body, start, final):
        if self.revision != self.bank.gen:
            self._invalidate()
            self.cancel.set()
        event, im = self._observe(body, start, final)
        event["procedures"] = self.procedures.copy()
        event["ticket"]["epoch"] = self.epoch
        self.log("screen", "observation", event)
        if final:
            self.cancel.set()
            if self.job:
                try:
                    self.job.result(timeout=max(0, self.guard.deadline - clock()))
                except Exception:
                    pass
                self.job = None
            if self._available() and self.guard.armed(clock()):
                self.policy.inspect(event, clock())
                self._submit("final")
                self._consume(event, im, True)
            self.stop("terminal", "model")
            return EMPTY
        if not self._available():
            self.stop("unsafe or terminal", "model")
            return EMPTY
        if self.recovery and self.recovery.recent:
            previous = self.recovery.recent[-1]
            if previous.index + 1 != self.bank.index or previous.binding != binding(
                event
            ):
                self.recovery.gap()
        self._boundary(event, im)
        if clock() - self.progress > 60:
            self.stop("no verified progress")
            return EMPTY
        if not self._available() or not self.guard.armed(clock()):
            self.stop("unsafe, terminal or deadline")
            return EMPTY
        decoder = self.decoder
        if self.recovery:
            self.visual = None
            if self.recovery.active:
                self.capture = start
                before = self._check(im)
                if before:
                    self.recovery.check(self._clearance(before), event["instruction"])
                else:
                    self.recovery.gap()
            decoder = self.recovery.wrap(decoder, self.bank, event, im)
        reply = self.bank.turn(body, decoder)
        self.revision = self.bank.gen
        pair, self.bank.proposed = self.bank.proposed, None
        if pair and not self.policy.pause.is_set():
            self.staged = Turn(
                self.bank.index,
                event["frame"]["digest"],
                self.epoch,
                self.bank.lineage(),
                start,
                self.revision,
                pair,
            )
        self.log("model", "proposal", [self.bank.index, reply])
        self.capture = start
        a = self._check(im)
        if not a or self.policy.pause.is_set() or not self._available():
            self.guard.reset()
            self.reason = "no independent clearance or veto"
            return EMPTY
        if self.recovery:
            self.recovery.check(self._clearance(a), event["instruction"])
        if self.recovery and self.staged:
            t = self.staged
            # A transition changes profiles before decoding this observation.
            profiles = {
                k: [v["version"], v["prompt"]] for k, v in self.bank.contexts.items()
            }
            self.visual = Capture(
                t.index,
                t.digest,
                event["frame"]["image"],
                t.epoch,
                t.path,
                t.revision,
                start,
                sha([event["instruction"], profiles]),
                self._clearance(a),
            )
        self.reference, self.rects = im, a["background"]
        self.expires, self.cert = a["expires"], self._identity(a)
        allowed = a["scope"]
        if self.limit is not None:
            allowed = dict(
                motion=allowed["motion"] and self.limit["motion"],
                keys=sorted(set(allowed["keys"]) & set(self.limit["keys"])),
            )
        output = self.guard.filter(reply, allowed, self.cert, start, clock())
        self.reason = self.guard.reason
        return output
