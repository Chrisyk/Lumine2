"""Opt-in visual-only evidence. The control thread is the sole publisher."""

import secrets
from dataclasses import dataclass
from time import monotonic

from .bank import packed, require, sha
from .cold import _decode_image
from .guard import equivalent
from .supervisor import unframe


@dataclass(frozen=True, slots=True)
class Capture:
    index: int
    digest: str
    image: str
    epoch: int
    lineage: tuple
    revision: int
    start: float
    binding: str
    clearance: str


def binding(event):
    return sha([event["instruction"], event["profiles"]])


class Recovery:
    LIMIT = 8
    USES = 4

    def __init__(self, ttl):
        self.ttl = min(8.0, ttl)
        self.evicted = self.skipped = self.fallbacks = 0
        self.last = ()
        self.clear()

    def clear(self):
        self.recent = self.active = ()
        self.review = None
        self.remaining = 0

    def gap(self):
        self.recent = self.active = ()
        self.remaining = 0

    def check(self, clearance, instruction):
        if (
            self.active
            and (
                self.active[-1].clearance != clearance
                or self.destination[2] != instruction
            )
        ) or (self.recent and self.recent[-1].clearance != clearance):
            self.gap()

    def append(self, capture):
        require(not self.recent or self.recent[-1].index < capture.index)
        self.evicted += int(len(self.recent) == self.LIMIT)
        self.recent = (*self.recent, capture)[-self.LIMIT :]

    def snapshot(self, request):
        """Reviewer thread. No lock across image inspection, no implicit extension."""
        p = self.review
        require(
            p is not None
            and request["nonce"] == p.nonce
            and packed(request["ticket"]) == p.original
        )
        now = monotonic()
        rows = tuple(c for c in self.recent if 0 <= now - c.start <= self.ttl)
        require(p is self.review and all(c.epoch == p.epoch for c in rows))
        require(monotonic() < p.end and not p.invalid)
        proof = secrets.token_hex(16)
        p.witness = (rows, proof, bool(p.witness))
        return [
            dict(
                index=c.index,
                digest=c.digest,
                image=c.image,
                epoch=c.epoch,
                lineage=c.lineage,
                revision=c.revision,
                proof=proof,
            )
            for c in rows
        ]

    def select(self, p, ops, bank, now):
        a = p.assignment
        require(
            p is self.review
            and p.state == "ready"
            and not p.event["final"]
            and type(a) is dict
            and set(a) - {"proof"} == {"boundary", "destination", "frames"}
            and p.attested
            and p.attested is p.witness
        )
        rows, proof, refreshed = p.attested
        # The nonce/ticket already identify the single-read native protocol.
        require((not refreshed and "proof" not in a) or a.get("proof") == proof)
        boundary, dest, frames = a["boundary"], a["destination"], a["frames"]
        require(
            type(boundary) is int
            and type(dest) is list
            and len(dest) == 3
            and type(frames) is list
            and 1 <= len(frames) <= self.LIMIT
            and len(ops) in (1, 2)
            and ops[-1][0] in ("push", "switch", "pop")
        )
        name, version, prompt = dest
        require(
            type(version) is int and ops[-1][1:] == [name] and name != bank.stack[-1]
        )
        if len(ops) == 2:
            require(ops[0] == ["create", name, prompt] and version == 1)
        else:
            require(p.event["profiles"][name] == [version, prompt])
        require(all(i < boundary for i in p.covered))
        witnessed = {c.index: c for c in rows}
        chosen = []
        ticket = p.event["ticket"]
        for row in frames:
            require(type(row) is list and len(row) == 2)
            i, digest = row
            require(
                type(i) is int
                and i < bank.index
                and (i == boundary if not chosen else i > chosen[-1].index)
            )
            c = witnessed[i]
            require(
                c in self.recent
                and c.digest == digest
                and c.epoch == p.epoch
                and c.binding == binding(p.event)
                and c.lineage == bank.lineage()
                and 0 <= now - c.start <= self.ttl
                and c.revision < bank.gen
                and (
                    c.revision < ticket["revision"]
                    if i < ticket["index"]
                    else c.revision == ticket["revision"] + 3
                    if i == ticket["index"]
                    else c.revision > ticket["revision"] + 3
                )
            )
            chosen.append(c)
        return tuple(chosen)

    def publish(self, selected, bank, instruction, rects):
        self.rects = rects
        self.active = selected
        self.destination = (bank.lineage(), bank.current()["prompt"], instruction)
        self.remaining = self.USES

    def wrap(self, decoder, bank, event, current):
        self.last = ()
        if not self.active:
            return decoder
        if self.destination != (
            bank.lineage(),
            bank.current()["prompt"],
            event["instruction"],
        ):
            self.active = ()
            return decoder
        active = self.active
        self.remaining -= 1
        if not self.remaining:
            self.active = ()

        def decode(messages, images, n):
            # Only prepend to the final user block. Existing SASH pairs stay intact.
            earlier = [
                m["observation_index"] for m in messages[:-1] if m["role"] == "user"
            ]
            floor = max(earlier, default=-1)
            seen = {event["frame"]["digest"]}
            extras = []
            now = monotonic()
            for c in reversed(active):
                if not 0 <= now - c.start <= self.ttl:
                    continue
                if c.index <= floor or c.digest in seen:
                    continue
                seen.add(c.digest)
                extras.append(c)
            # Preserve the boundary when a run of slight neutral variations
            # would otherwise occupy both available slots. Never equate
            # approximate RGB with identity or delete the only subtle cue.
            slots = max(0, 3 - len(images))
            if len(extras) > slots:
                self.skipped += len(extras) - slots
                if slots and self.rects:
                    # Deprioritize repeated background variants only under
                    # pressure. Compatibility is never ownership evidence.
                    distinct, variants = [], []
                    for c in extras:
                        with unframe({"image": c.image}) as old:
                            same = equivalent(current, old, self.rects)
                        (variants if same else distinct).append(c)
                    if distinct and variants:
                        extras = distinct + variants[:1]
                if (
                    len(extras) > slots
                    and slots
                    and extras[-1].index == active[0].index
                ):
                    extras = extras[: slots - 1] + [extras[-1]]
                else:
                    extras = extras[:slots]
                extras.sort(key=lambda c: c.index, reverse=True)
            if not extras:
                return decoder(messages, images, n)
            now = monotonic()
            extras = [c for c in reversed(extras) if 0 <= now - c.start <= self.ttl]
            if not extras:
                return decoder(messages, images, n)
            return augmented(decoder, messages, images, n, extras, self)

        return decode


def augmented(decoder, messages, images, n, extras, audit):
    """Native adapter after SASH parsing. Capacity rejection precedes sampling."""
    blocks = [dict(type="image_url", image_url=dict(url=c.image)) for c in extras]
    user = dict(messages[-1], content=blocks + messages[-1]["content"])
    inputs = images[:-1] + [_decode_image(c.image) for c in extras] + images[-1:]
    audit.last = tuple(c.index for c in extras)
    try:
        return decoder(messages[:-1] + [user], inputs, n)
    except ValueError as exc:
        if exc.args != ("cold prefix capacity",):
            raise
        audit.fallbacks += 1
        audit.last = ()
        return decoder(messages, images, n)
