"""Read-only mint signature reconciliation with a resumable local checkpoint."""
import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import urlparse


def lines(path):
    if path:
        openfn = gzip.open if str(path).endswith(".gz") else open
        with openfn(path, "rt") as src:
            for line in src:
                yield json.loads(line)


def seen_candidates(path, mint, start, end):
    signatures, totals, reasons = set(), Counter(), Counter()
    for item in lines(path):
        t = item.get("t")
        if type(t) is not int or not start <= t < end:
            continue
        clock = item.get("curve_clock")
        if not isinstance(clock, dict):
            continue
        for key in ("observed", "admitted", "details_omitted", "followups_omitted"):
            count = clock.get(key)
            if type(count) is int:
                totals[key] += count
        reasons.update(clock.get("rejected", {}))
        for row in clock.get("quotes", []):
            if row.get("mint") == mint and isinstance(row.get("signature"), str):
                signatures.add(row["signature"])
    return signatures, dict(totals), dict(reasons)


def seen_raw(path, start, end):
    return {row["signature"] for row in lines(path)
            if row.get("kind") == "ws" and isinstance(row.get("signature"), str)
            and type(row.get("wall_ns")) is int
            and start * 10**9 <= row["wall_ns"] < end * 10**9}


def rpc(url, method, params, timeout):
    request = json.dumps(dict(id=1, jsonrpc="2.0", method=method, params=params))
    p = subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), "-w", "\n%{http_code}",
         "-H", "content-type: application/json", "--data-binary", request, url],
        text=True, capture_output=True, timeout=timeout + 3, check=False)
    if p.returncode:
        return None, "timeout" if p.returncode == 28 else "transport_" + str(p.returncode)
    data, sep, status = p.stdout.rpartition("\n")
    if not sep or status != "200":
        return None, "http_" + status if sep and status.isdigit() else "malformed_http"
    try:
        x = json.loads(data)
    except ValueError:
        return None, "bad_json"
    if not isinstance(x, dict) or x.get("id") != 1:
        return None, "bad_rpc_reply"
    if isinstance(x.get("error"), dict):
        return None, "rpc_" + str(x["error"].get("code", "unknown"))
    if "result" not in x:
        return None, "missing_result"
    return x["result"], "null" if x["result"] is None else "ok"


def checkpoint(path, state):
    """Write privacy-sensitive public signatures locally with restricted mode."""
    temp = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w") as out:
            json.dump(state, out, sort_keys=True, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def index(call, a):
    contract = dict(mint=a.mint, start=a.start, end=a.end, provider=urlparse(a.rpc).hostname,
                    page_size=a.page_size, checkpoint_schema=1)
    if a.state.exists():
        state = json.loads(a.state.read_text())
        if state.get("contract") != contract:
            raise ValueError("checkpoint belongs to a different contract")
    else:
        state = dict(contract=contract, before=None, rows={}, pages=0, null_times=0,
                     latest_time=None, earliest_time=None, last_slot=None,
                     crossed=False, bad_rows=0, order_warnings=0, request_status={})
    stats = Counter(state["request_status"])
    for _ in range(a.max_pages):
        if state["crossed"]:
            break
        cfg = {"commitment": "finalized", "limit": a.page_size}
        if state["before"]:
            cfg["before"] = state["before"]
        for retry in range(a.retries + 1):
            values, status = call("getSignaturesForAddress", [a.mint, cfg])
            stats[status] += 1
            if status == "ok" or retry == a.retries:
                break
            time.sleep(.5 * (retry + 1))
        state["request_status"] = dict(stats)
        if status != "ok" or not isinstance(values, list) or not values:
            checkpoint(a.state, state)
            break
        before = None
        for row in values:
            if not isinstance(row, dict) or not isinstance(row.get("signature"), str):
                state["bad_rows"] += 1
                continue
            before = row["signature"]
            when, slot = row.get("blockTime"), row.get("slot")
            if type(slot) is int:
                if state["last_slot"] is not None and slot > state["last_slot"]:
                    state["order_warnings"] += 1
                state["last_slot"] = slot
            else:
                state["bad_rows"] += 1
            if type(when) is not int:
                state["null_times"] += 1
                continue
            prev_lo, prev_hi = state["earliest_time"], state["latest_time"]
            state["earliest_time"] = when if prev_lo is None else min(when, prev_lo)
            state["latest_time"] = when if prev_hi is None else max(when, prev_hi)
            if when < a.start:
                state["crossed"] = True
            if a.start <= when < a.end:
                if "err" not in row:
                    state["bad_rows"] += 1
                candidate = [when, slot, "err" in row and row["err"] is None]
                prior = state["rows"].setdefault(before, candidate)
                if prior != candidate:
                    state["bad_rows"] += 1
        state["pages"] += 1
        if before is None or before == state["before"]:
            state["bad_rows"] += 1
            checkpoint(a.state, state)
            break
        state["before"] = before
        checkpoint(a.state, state)
    return state


def summary(state, gate, raw, has_sidecar):
    meta = {k: v for k, v in state.items() if k not in ("rows", "before")}
    end = state["contract"]["end"]
    success = {sig for sig, value in state["rows"].items() if value[2]}
    finalized_boundaries = bool(state["crossed"] and state["latest_time"] is not None
                                and state["latest_time"] >= end and not state["null_times"]
                                and not state["bad_rows"] and not state["order_warnings"])
    return dict(address_index=meta, index_time_boundaries_reached=finalized_boundaries,
                address_index_success_count=len(success),
                address_index_total_count=len(state["rows"]),
                indexed_success_in_decoder=len(success & gate),
                indexed_success_in_raw_receipts=len(success & raw) if has_sidecar else None,
                local_gate_signature_count=len(gate),
                local_raw_signature_count=len(raw) if has_sidecar else None,
                limit="Mint-index signatures include non-trades; unknown deliveries outside the grace window"
                      " or raw-log decoder causes cannot be identified without separate audit.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mint", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--rpc", default="https://api.mainnet-beta.solana.com")
    p.add_argument("--state", type=Path, required=True, help="Local writable checkpoint outside the Git repo.")
    p.add_argument("--clock", type=Path, help="The application's .curveclock.jsonl.gz file.")
    p.add_argument("--sidecar", type=Path, help="Optional raw, pre-decoder WS recorder JSONL.")
    p.add_argument("--grace", type=int, default=5)
    p.add_argument("--page-size", type=int, default=1000)
    p.add_argument("--max-pages", type=int, default=35, help="Limit per invocation.")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--timeout", type=int, default=18)
    a = p.parse_args()
    if not (a.end > a.start and 1 <= a.page_size <= 1000 and 1 <= a.max_pages <= 50
            and 0 <= a.grace <= 60 and 0 <= a.retries <= 2 and 1 <= a.timeout <= 60):
        p.error("invalid time, retry or page bounds")
    gate, totals, reasons = seen_candidates(a.clock, a.mint, a.start-a.grace, a.end+a.grace)
    a.state.parent.mkdir(parents=True, exist_ok=True)
    raw = seen_raw(a.sidecar, a.start-a.grace, a.end+a.grace)
    state = index(lambda method, params: rpc(a.rpc, method, params, a.timeout), a)
    out = summary(state, gate, raw, a.sidecar is not None)
    out.update(local_gate_counts_including_grace=totals, local_gate_reasons_including_grace=reasons)
    print(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
