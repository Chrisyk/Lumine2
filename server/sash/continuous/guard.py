"""Independent offline output interlock. Never modifies a proposal into a different action."""

from sash.protocol.action_validation import parse_output as strict

from .client_protocol import BLOCKED_KEYS, parse_output
from .cold import require

EMPTY = "<|action_start|>0 0 0<|action_sep|><|action_end|>"
ALLOWED = (
    set("abcdefghijklmnopqrstuvwxyz0123456789")
    | set(["space", "left", "right", "up", "down", "LMB", "RMB"])
) - BLOCKED_KEYS


def scope(s):
    require(
        type(s) is dict and set(s) == {"motion", "keys"} and type(s["motion"]) is bool
    )
    require(
        type(s["keys"]) is list and len(s["keys"]) <= 48 and set(s["keys"]) <= ALLOWED
    )


def slices(raw):
    return parse_output(raw)[1]


class Guard:
    def __init__(self):
        self.deadline = None
        self.stopped = False
        self.reset()
        self.release = False
        self.quiet = 0

    def reset(self):
        self.last = None
        self.reason = "held"

    def grant(self, now):
        require(self.deadline is None and not self.stopped)
        self.deadline = now + 300

    def armed(self, now):
        return (
            not self.stopped and self.deadline is not None and now + 0.2 < self.deadline
        )

    def filter(self, raw, s, digest, start, now):
        stable = self.last == digest
        self.last = digest
        self.reason = "release"
        if self.release:
            self.release = False
            return EMPTY
        self.reason = "held or expired"
        if not self.armed(now) or not 0 <= now - start <= 1:
            self.reset()
            return EMPTY
        self.reason = "unstable"
        if not stable:
            return EMPTY
        self.reason = "invalid or outside scope"
        try:
            scope(s)
            require(raw.startswith("<|action_start|>"))
            _, actions = strict(raw, max_mouse_delta=512, max_wheel_delta=0)
            keys = [k for _, ks in actions for k in ks]
            require(set(keys) <= set(s["keys"]))
            moving = any(any(m) for m, _ in slices(raw))
            require(not moving or s["motion"])
            if keys:
                require(not moving and len(keys) == 1 and actions[0][1] == keys)
                self.reason = "settling"
                require(start >= self.quiet)
                self.release = True
                self.quiet = now + 0.4
            elif moving:
                self.quiet = now + 0.25
            self.reason = "accepted"
            return raw
        except (ValueError, TypeError, AttributeError):
            return EMPTY


def background(rects):
    require(type(rects) is list and len(rects) <= 4)
    area = 0
    for rect in rects:
        require(
            type(rect) is list
            and len(rect) == 5
            and all(type(n) is int and n >= 0 for n in rect)
        )
        x, y, w, h, limit = rect
        require(w * h > 0 and x + w <= 1280 and y + h <= 720 and 0 < limit <= 12)
        area += w * h
    require(area <= 1280 * 720 // 8)
    return rects


def equivalent(ref, latest, rects):
    """Require exact RGB outside certified rectangles and a uniform shift within."""
    from PIL import ImageChops

    if latest.mode != "RGB" or latest.size != ref.size:
        return False
    diff = ImageChops.difference(ref, latest)
    for x, y, w, h, limit in background(rects):
        box = (x, y, x + w, y + h)
        a, b = ref.crop(box), latest.crop(box)
        for sub in (ImageChops.subtract(a, b), ImageChops.subtract(b, a)):
            if any(lo != hi or hi > limit for lo, hi in sub.getextrema()):
                return False
        diff.paste((0, 0, 0), box)
    return diff.getbbox() is None
