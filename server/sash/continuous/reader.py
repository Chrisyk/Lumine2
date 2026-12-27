"""File transport for one trusted external Supervisor per session."""

import json
import os
import secrets
import time


def wait_for(path, matches):
    end = time.monotonic() + 3
    while time.monotonic() < end:
        try:
            obj = json.loads(path.read_bytes())
            if matches(obj):
                return obj
        except FileNotFoundError:
            pass
        time.sleep(0.01)
    raise TimeoutError(path.name)


def send(path, body):
    temp = path.with_name("." + secrets.token_hex(16))
    try:
        with os.fdopen(
            os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w"
        ) as f:
            json.dump(body, f)
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def refresh(home, request):
    directory = home / "visual-review"
    key = dict(nonce=request["nonce"], ticket=request["ticket"])

    def matches(row):
        return all(row.get(k) == v for k, v in key.items())

    advertisement = wait_for(directory / "contract.json", matches)
    if "recovery=" not in advertisement["contract"]:
        raise ValueError("missing recovery contract")
    key["id"] = secrets.token_hex(16)
    send(directory / "fetch.json", key)
    result = wait_for(directory / "snapshot.json", matches)
    end = time.monotonic() + 2
    while (directory / "fetch.json").exists():
        if time.monotonic() >= end:
            raise TimeoutError("fetch not consumed")
        time.sleep(0.01)
    return result["frames"]
