import hashlib
import json
import os
import stat
import time
import zlib

from .bank import packed, require


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def unpack(data):
    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    packed(obj)
    return obj


def read(path, limit=16384):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(fd)
        require(
            stat.S_ISREG(info.st_mode)
            and info.st_uid == os.getuid()
            and info.st_size <= limit
        )
        data = f.read(limit + 1)
        require(len(data) == info.st_size)
        return data


def publish(path, data, replace=False):
    tmp = path.with_name("." + path.name + ".tmp")
    with os.fdopen(
        os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb"
    ) as f:
        f.write(data)
    if replace:
        tmp.replace(path)
    else:
        os.link(tmp, path)
        tmp.unlink()


def audit_bytes(directory):
    # A concurrent publish may unlink its temporary hard link after readdir.
    # Retry the quota scan on that race only. Never skip a permanent entry.
    try:
        return sum(p.stat().st_size for p in directory.iterdir())
    except FileNotFoundError as exc:
        require(exc.filename and os.path.basename(exc.filename).startswith("."))
        return sum(p.stat().st_size for p in directory.iterdir())


def record(home, source, kind, value):
    data = value if type(value) is bytes else packed(value)
    digest = hashlib.sha256(data).hexdigest()
    path = home / "audit" / digest
    if not path.exists():
        encoded = zlib.compress(data, 1)
        require(audit_bytes(path.parent) + len(encoded) < 1024**3)
        publish(path, encoded)
    row = packed([time.monotonic(), source, kind, digest]) + b"\n"
    with (home / "events").open("ab") as log:
        require(log.tell() < 8 * 1024**2)
        log.write(row)
