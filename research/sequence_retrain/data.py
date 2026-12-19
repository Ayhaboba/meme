"""Reproducible, *non-causal proxy* training rows from the pinned Cented archive."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gzip
from hashlib import file_digest
import io
from itertools import groupby
import json
from math import isfinite, log, log1p
from pathlib import Path
from zipfile import ZipFile

PIN = "3732459dda85e3ecc78f69894043f1779290b1a64b93148f0fb588eb3668d1c9"
COHORTS = dict(train="july", validation="earlier", test="pump")
HEADER = ("mint", "ts", "wallet", "side", "amount_sol", "reserve_sol", "price_sol")
PUMP_HEADER = ("ts","slot","tx_index","instr_index","mint","wallet","side","amount_sol","amount_token","reserve_sol","price_sol")
FEATURES = ("log1p_trades", "log1p_volume_sol", "buy_volume_share",
            "log1p_unique_buyers", "log_close_over_first_observed_price",
            "log1p_last_virtual_reserve", "occupied")
EXEC = dict(delay_s=2, entry_grace_s=1, hold_s=5, exit_grace_s=3,
            size_usd=.75, sol_usd=57.75, network_fee_sol=.00013,
            venue_fee_frac=.0125, slippage_frac=.0025)
LOOKBACK = 15
SPAN = sum(EXEC[k] for k in ("delay_s", "entry_grace_s", "hold_s", "exit_grace_s"))


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def sha(path):
    with open(path, "rb") as f:
        return file_digest(f, "sha256").hexdigest()


def read_member(z, member):
    names = [name for name in z.namelist() if name.endswith("/data/" + member + ".csv.gz")]
    if len(names) != 1:
        raise ValueError(f"{member}: expected exactly one matching member")
    tapes, counts = defaultdict(list), Counter(raw=0, malformed=0, exact_duplicate=0, valid=0)
    with z.open(names[0]) as blob, gzip.GzipFile(fileobj=blob) as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
        if tuple(reader.fieldnames or ()) != (PUMP_HEADER if member == "pump" else HEADER):
            raise ValueError(f"{member}: unexpected CSV header")
        for r in reader:
            counts["raw"] += 1
            try:
                mint, t = r["mint"], int(r["ts"])
                sol, reserves, price = (float(r[k]) for k in HEADER[4:])
                if not mint or r["side"] not in ("buy", "sell") or t < 0 or not all(
                    isfinite(v) and v > 0 for v in (sol, reserves, price)
                ):
                    raise ValueError
            except (TypeError, ValueError):
                counts["malformed"] += 1
                continue
            order = () if member != "pump" else tuple(int(r[key]) for key in ("slot","tx_index","instr_index"))
            tapes[mint].append((t, r["wallet"], r["side"] == "buy", sol, reserves, price, *order))
            counts["valid"] += 1
    for mint, tape in tapes.items():
        # This archive has no tx ID. Exact equality is only a conservative duplicate heuristic.
        tapes[mint] = sorted(dict.fromkeys(tape), key=lambda row: (row[0], row[6:]))
        counts["exact_duplicate"] += len(tape) - len(tapes[mint])
    return names[0], tapes, counts


def features(t, history):
    by_sec = {sec: list(rows) for sec, rows in groupby(history, key=lambda row: row[0])}
    first = history[0][5]
    seq = []
    for sec in range(t - LOOKBACK + 1, t + 1):
        rows = by_sec.get(sec, ())
        if not rows:
            seq.append([0.] * len(FEATURES))
        else:
            volume = sum(r[3] for r in rows)
            seq.append([
                log1p(len(rows)), log1p(volume), sum(r[3] for r in rows if r[2]) / volume,
                log1p(len({r[1] for r in rows if r[1] and r[2]})),
                log(rows[-1][5] / first), log1p(rows[-1][4]), 1.,
            ])
    return seq


def first_signal(tape, start, end):
    left = right = 0
    for t, group in groupby(tape, key=lambda r: r[0]):
        right += sum(1 for _ in group)
        if t < start + LOOKBACK:
            continue
        if t + SPAN >= end:
            break
        while tape[left][0] <= t - LOOKBACK:
            left += 1
        if right - left >= 8 and len({r[1] for r in tape[left:right] if r[1] and r[2]}) >= 3:
            return t, features(t, tape[left:right]), tape[right-1][4]
    return None


def outcome(tape, t):
    e = EXEC
    pending = dict(entry_time=None, exit_time=None, exit_available=None, net_return=None,
                   entry_available=False, label_ready_time=t+e["delay_s"]+e["entry_grace_s"],
                   entry_order_ambiguous=None, exit_order_ambiguous=None, status="no_entry")
    i = bisect_left(tape, (t + e["delay_s"],))
    if i == len(tape) or tape[i][0] > pending["label_ready_time"]:
        return pending
    entry = tape[i]
    end = entry[0] + e["hold_s"] + e["exit_grace_s"]
    j = bisect_left(tape, (entry[0] + e["hold_s"],))
    pending.update(entry_time=entry[0], entry_available=True, label_ready_time=end,
                   entry_order_ambiguous=i+1 < len(tape) and tape[i+1][0] == entry[0],
                   exit_available=False, status="unknown_exit")
    if j == len(tape) or tape[j][0] > end:
        return pending
    out = tape[j]
    sx, sy = entry[4], entry[4] / entry[5]
    ss = (e["size_usd"] / e["sol_usd"] - e["network_fee_sol"]) / (1 + e["venue_fee_frac"])
    token = sy * ss / (sx + ss) * (1 - e["slippage_frac"])
    ox, oy = out[4], out[4] / out[5]
    v = max(0., (
        ox * token / (oy + token) * (1 - e["venue_fee_frac"]) *
        (1 - e["slippage_frac"]) - e["network_fee_sol"]
    ) * e["sol_usd"])
    pending.update(exit_time=out[0], exit_available=True, net_return=v / e["size_usd"] - 1,
                   exit_order_ambiguous=j+1 < len(tape) and tape[j+1][0] == out[0], status="priced")
    # Keep readiness at the fixed timeout; archive timestamps are not receipt times.
    return pending


def extract(archive, target, manifest):
    if sha(archive) != PIN:
        raise ValueError("archive hash mismatch")
    if target.exists() or manifest.exists() or target.resolve() == manifest.resolve():
        raise ValueError("refusing existing or shared output path")
    all_mints, splits = set(), {}
    last_end = None
    with ZipFile(archive) as z, target.open("x", encoding="utf-8") as out:
        for split, member in COHORTS.items():
            name, tapes, counts = read_member(z, member)
            lo = min(tape[0][0] for tape in tapes.values())
            hi = max(tape[-1][0] for tape in tapes.values()) + 1
            if last_end is not None and lo < last_end:
                raise ValueError("overlapping archive cohort bounds")
            overlap = len(all_mints & tapes.keys())
            rows = []
            outcomes = Counter()
            for mint, tape in tapes.items():
                if mint in all_mints:
                    continue
                signal = first_signal(tape, lo, hi)
                if signal is None:
                    continue
                t, steps, depth = signal
                label = outcome(tape, t)
                outcomes[label["status"]] += 1
                rows.append(dict(id=f"{mint}:{t}", mint=mint, decision_time=t,
                    step_times=list(range(t-LOOKBACK+1,t+1)), steps=steps,
                    split=split, source=member, tier="archive_proxy",
                    execution_scenario="base_proxy_2s", source_clock="archive_event_s",
                    venue="pumpfun_sol_archive_tag", quote_provenance="archive_tag_unverified",
                    blockers=["no_receipt_or_proof_clock", "no_quote_mint_proof",
                              "virtual_reserves_and_scenario_fees_only"],
                    depth_sol=depth, **EXEC, **label))
            if not rows:
                raise ValueError(f"{split}: no eligible archive proxy cohort")
            rows.sort(key=lambda r: (r["decision_time"],r["mint"]))
            for row in rows:
                out.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            splits[split] = dict(member=name, mints=len(tapes), repeated_mints_excluded=overlap,
                rows_raw=counts["raw"], rows_malformed=counts["malformed"],
                rows_exact_duplicate_heuristic=counts["exact_duplicate"],
                rows_valid_before_dedup=counts["valid"], from_s=lo, until_s_exclusive=hi,
                from_utc=utc(lo), through_exclusive_utc=utc(hi), decisions=len(rows),
                status_counts=dict(outcomes),
                ambiguous_entry=sum(r["entry_order_ambiguous"] is True for r in rows),
                ambiguous_exit=sum(r["exit_order_ambiguous"] is True for r in rows))
            all_mints.update(tapes)
            last_end = hi
    result = dict(schema="meme.sequence-proxy.v1", tier="archive_proxy", fresh_holdout=False,
        sequence_features=FEATURES, source_sha256=PIN, corpus_sha256=sha(target),
        execution_scenario="base_proxy_2s", execution=EXEC, lookback_s=LOOKBACK,
        label_purge_s=SPAN, causal_admitted_count=None, split_meta=splits)
    with manifest.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    a = p.parse_args()
    print(json.dumps(extract(a.archive,a.out,a.manifest),indent=2))


if __name__ == "__main__":
    main()
