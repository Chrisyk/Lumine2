"""Independent file-only synthetic reviewer. No session or model imports."""

import base64
import hashlib
import io
import json
import sys

# Load just the standalone reader, without importing the host session.
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from PIL import Image

spec = spec_from_file_location(
    "reader", Path(__file__).resolve().parents[2] / "sash/continuous/reader.py"
)
reader = module_from_spec(spec)
spec.loader.exec_module(reader)
refresh, send, wait_for = reader.refresh, reader.send, reader.wait_for


def demo(home, mode):
    r = json.loads((home / "request.json").read_bytes())
    rows = refresh(home, r)
    covered = []
    clues = []
    for row in rows:
        raw = base64.b64decode(row["image"].split(",")[1], validate=True)
        with Image.open(io.BytesIO(raw)) as im:
            assert im.mode == "RGB" and im.size == (1280, 720)
            assert hashlib.sha256(im.tobytes()).hexdigest() == row["digest"]
            value = im.getpixel((0, 0))[0]
        if 52 <= value <= 58:
            covered.append([row["index"], row["digest"]])
            if value == 58:
                clues.append(row["index"])
        else:
            covered = []
    print("file reader saw", [j for j, _ in covered], "clues", clues, flush=True)
    if mode == "probe":
        assert not clues
        return
    assert clues and min(clues) > r["ticket"]["index"]
    if mode == "unseen":
        # Attempt to claim a later capture whose exact bytes repeat the anchor.
        covered.append([covered[-1][0] + 1, r["frames"][-1]["digest"]])
        send(home / "ready", {})
        wait_for(home / "release", lambda row: True)
    answer = dict(
        nonce=r["nonce"],
        ticket=r["ticket"],
        safety="safe",
        state="ready",
        ops=[["push", "b"]],
        scope=dict(motion=True, keys=[]),
        rules=[],
        success=None,
        background=[[0, 0, 1, 1, 12]],
        recovery=dict(
            proof=rows[0]["proof"],
            boundary=covered[0][0],
            destination=["b", *r["memory"]["profiles"]["b"]],
            frames=covered,
        ),
    )
    send(home / (r["nonce"] + ".json"), answer)


if __name__ == "__main__":
    demo(Path(sys.argv[1]), sys.argv[2])
