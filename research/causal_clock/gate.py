"""Offline gate: the furthest *locally available* stage of one quote revision.

Each stamp is [collector_run_clock_id, monotonic_ns]. Input must come from an
append-only recorder; a made-up stamp is not evidence. One JSON object per line
on stdin, one verdict per line on stdout. Block time is never read.
"""
import json
import sys
import time
import uuid
from collections.abc import Mapping


class RunClock:
    """Create once per trusted capture run; never reconstruct an old ID offline."""
    def __init__(self):
        self.run_id = uuid.uuid4().hex

    def stamp(self):
        return [self.run_id, time.monotonic_ns()]


def _valid(mark):
    return (isinstance(mark, (tuple, list)) and len(mark) == 2
            and isinstance(mark[0], str) and len(mark[0]) == 32
            and all(c in "0123456789abcdef" for c in mark[0])
            and type(mark[1]) is int and mark[1] >= 0)


def stage_at(row, decision):
    """Only 'quote_ready' passes this gate. Admission is NOT a fill or a BUY."""
    if not isinstance(row, Mapping) or not _valid(decision):
        return "unavailable"
    if row.get("origin") not in ("live_ws", "live_http"):
        return "unavailable"
    domain, cutoff = decision
    last, stage = -1, "unavailable"
    for field, result in (("received", "received"), ("decoded", "decoded"),
                          ("proof_ready", "quote_ready")):
        mark = row.get(field)
        if not _valid(mark) or mark[0] != domain or not last < mark[1] < cutoff:
            break
        if field == "proof_ready":
            key = row.get("quote_id")
            if not isinstance(key, str) or not key.strip() or row.get("verified_for") != key:
                break  # Successful upstream proof must bind this exact quote revision.
        last, stage = mark[1], result
    if stage == "quote_ready" and row.get("path") != "inline":
        pub = row.get("published")
        if not (row.get("path") == "queued" and _valid(pub) and pub[0] == domain
                and last < pub[1] < cutoff):
            return "verified_not_published"
    return stage


def main():
    for line in sys.stdin:
        try:
            row = json.loads(line)
            decision = row.get("decision") if isinstance(row, dict) else None
            stage = stage_at(row, decision)
        except (json.JSONDecodeError, RecursionError, ValueError):
            stage = "unavailable"
        print(json.dumps({"stage": stage, "available": stage == "quote_ready"}))


if __name__ == "__main__":
    main()
