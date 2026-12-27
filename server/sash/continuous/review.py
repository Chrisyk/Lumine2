"""Trusted, in-process review bridge. No decoder handle in the reviewer API."""

from .bank import require
from .fsm import rgb
from .supervisor import unframe


def inspect_suffix(snapshot, request, destination, matches):
    """Return sparse visual coverage only, never a clearance, route or action."""
    name, version, prompt = destination
    require(request["memory"]["profiles"][name] == [version, prompt])
    rows = snapshot(request)
    anchor = request["ticket"]["index"]
    request_frames = {f["index"]: f["digest"] for f in request["frames"]}
    covered = []
    for f in rows:
        i = f["index"]
        require(f["epoch"] == request["ticket"]["epoch"])
        require([k for k, v in f["lineage"]] == request["ticket"]["stack"])
        require(all(request["memory"]["profiles"][k][0] == v for k, v in f["lineage"]))
        if i in request_frames:
            require(f["digest"] == request_frames[i])
        with unframe(f) as im:
            require(rgb(im) == f["digest"])
            verdict = matches(im)
        if verdict is not True:
            covered = []
            continue
        if covered and i != covered[-1][0] + 1:
            covered = []
        covered.append([i, f["digest"]])
    if not covered or covered[-1][0] < anchor:
        return None
    return dict(
        proof=rows[0]["proof"],
        boundary=covered[0][0],
        destination=list(destination),
        frames=covered,
    )
