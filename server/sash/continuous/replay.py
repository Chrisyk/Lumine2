"""File-only replay. Neutral decoder by default. No actuation."""

import argparse
import base64
import io
import sys
from pathlib import Path

from PIL import Image

from .fsm import ContinuousSession
from .offline import EMPTY, Session, packed, require, unpack


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("--grant", action="store_true")
    parser.add_argument("--native", type=Path)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Use asynchronous review with delivery held and no local clearance",
    )
    args = parser.parse_args()
    decoder = lambda *_: EMPTY
    if args.native:
        require(args.grant)
        from .native import Native

        decoder = Native(args.native)
    session = ContinuousSession if args.continuous else Session
    with session(args.directory, decoder) as s:
        if args.grant:
            s.grant()
        while line := sys.stdin.buffer.readline(4300000):
            row = unpack(line)
            require(set(row) == {"index", "image"})
            try:
                im = Image.open(
                    io.BytesIO(base64.b64decode(row["image"], validate=True)),
                    formats=["JPEG", "PNG"],
                )
            except Exception:
                im = None
            i = row["index"]
            batch = s.step(im, i)
            s.ack(i, [])
            print(
                packed(dict(index=i, batch=batch, status=s.status)).decode(), flush=True
            )
            if s.status["stopped"]:
                break


if __name__ == "__main__":
    main()
