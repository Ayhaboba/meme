"""Validate and select a single evidence stream, never infer an event or its price."""
import json
import math
from collections import Counter
from pathlib import Path

SCHEMA = "meme.replay-event.v1"
CLOCK = {"archive_proxy": "archive_event_s", "synthetic": "synthetic_s"}
KINDS = ("quote", "decision", "buy", "sell", "unknown", "timeout", "gap")
POLICIES = ("candidate", "random", "wait")
UNIT = "SOL/token"


def price(row, field, units):
    val, unit = row.get(field), row.get(units)
    if val is None and unit is None:
        return
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0 or unit != UNIT:
        raise ValueError(f"{field} must have a positive finite value and {UNIT}; otherwise both fields must be null")


def validate(row):
    if not isinstance(row, dict) or row.get("schema") != SCHEMA:
        raise ValueError(f"expected a {SCHEMA} object")
    for key in ("event_id", "opportunity_id", "mint", "reason"):
        if not isinstance(row.get(key), str) or (key != "reason" and not row[key].strip()):
            raise ValueError(f"missing/invalid {key}")
    if row.get("tier") not in CLOCK or row.get("source_clock") != CLOCK[row["tier"]]:
        raise ValueError("unrecognized tier/clock pair; no fallback to a different clock")
    if row.get("kind") not in KINDS or row.get("policy") not in POLICIES:
        raise ValueError("unrecognized event kind/policy")
    ts = row.get("time_s")
    if type(ts) is not int or not 0 <= ts <= 253402300799:
        raise ValueError("time_s must be whole non-negative seconds")
    if not {"value", "unit"} <= row.keys():
        raise ValueError("missing value or unit (use explicit null when unpriced)")
    price(row, "value", "unit")
    price(row, "effective_value", "effective_unit")
    kind = row["kind"]
    if kind == "quote" and row["value"] is None:
        raise ValueError("unpriced quote: use gap/unknown instead")
    if kind not in ("buy", "sell", "quote") and row["value"] is not None:
        raise ValueError(f"{kind} must not be assigned a chart price")
    if kind not in ("buy", "sell") and row.get("effective_value") is not None:
        raise ValueError(f"{kind} cannot have an execution price")
    return row


def records(path):
    with Path(path).open(encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield validate(json.loads(line))
                except (ValueError, TypeError) as err:
                    raise ValueError(f"line {i}: {err}") from err


def list_streams(path):
    return Counter((r["mint"], r["policy"], r["tier"]) for r in records(path))


def select(path, mint=None, policy=None, tier=None, opportunity=None,
           start=None, end=None, max_rows=12000):
    if start is not None and end is not None and end < start:
        raise ValueError("end must not precede start")
    seen = set()
    selected, clock_key = [], None
    for r in records(path):
        fields = ((mint, "mint"), (policy, "policy"), (tier, "tier"),
                  (opportunity, "opportunity_id"))
        if any(value is not None and value != r[field] for value, field in fields):
            continue
        if (start is not None and r["time_s"] < start) or (end is not None and r["time_s"] > end):
            continue
        stream = (r["mint"], r["policy"], r["tier"])
        if clock_key is not None and stream != clock_key:
            raise ValueError("multiple streams selected: use --list, then --mint, --policy and/or --tier")
        clock_key = stream
        key = r["event_id"]
        if key in seen:
            raise ValueError(f"duplicate event_id in selected stream: {key}")
        seen.add(key)
        selected.append(r)
        if len(selected) > max_rows:
            raise ValueError(f"more than {max_rows} events: narrow --from-s/--to-s or --opportunity")
    if not selected:
        raise ValueError("no events for this selection; inspect --list")
    # Keep ingestion order among ties for table display only; no intra-second inference.
    return sorted(selected, key=lambda r: r["time_s"])
