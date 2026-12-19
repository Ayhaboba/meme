"""Audit BR-01-shaped summary aggregates; never grants deployment."""
import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

START = Decimal("20")
STAKE = Decimal("0.75")
MIN_MATCH_SHARE = Decimal("0.5")  # screening proposal; report, not profitability proof
MAX_UNKNOWN_SHARE = Decimal("0.05")
MODES = ("base", "adverse")


def number(row, field):
    x = row[field]
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError(f"{field}: must be a finite JSON number")
    return Decimal(str(x))


def count(row, field):
    x = row[field]
    if type(x) is not int or x < 0:
        raise ValueError(f"{field}: must be a nonnegative integer")
    return x


def close(actual, expected, message):
    if abs(actual - expected) > Decimal("0.000001"):
        raise ValueError(message)


def ledger(row, label):
    n = {k: count(row, k) for k in (
        "signals", "attempts", "blocked_position", "blocked_budget",
        "buys", "no_entry", "priced", "unknown",
    )}
    if (n["signals"] != n["attempts"] + n["blocked_position"] + n["blocked_budget"]
        or n["attempts"] != n["buys"] + n["no_entry"]
        or n["buys"] != n["priced"] + n["unknown"]
        or n["unknown"] > 1):
        raise ValueError(f"{label}: impossible funnel or multiple unresolved positions")
    cash, known, locked, network, stress = (
        number(row, t) for t in ("cash", "known", "locked_principal", "unknown_entry_network", "stress")
    )
    if min(cash, locked, network) < 0 or (not n["unknown"] and network) or (not n["priced"] and known):
        raise ValueError(f"{label}: impossible money fields")
    close(locked, STAKE * n["unknown"], f"{label}: stake lock mismatch")
    close(cash, START + known - locked - network, f"{label}: cash does not reconcile")
    close(stress, cash - START, f"{label}: stress must equal cash minus start")
    return n, cash, known


def audit(x):
    s = x["selection"]
    n, matched, unmatched = (count(s, t) for t in ("signal_clocks", "matched", "unmatched"))
    if n != matched + unmatched:
        raise ValueError("match counts do not reconcile")
    reasons = ["AGGREGATES_ONLY", "ONE_RESEARCH_WINDOW_NOT_EXTERNAL_VALIDATION",
               "FULL_FEE_PROVENANCE_AND_OWN_EXECUTION_NOT_VERIFIED"]
    if not n or Decimal(matched) / n < MIN_MATCH_SHARE:
        reasons += ["LOW_MATCH_COVERAGE"]
    rows = {}
    deltas = []
    for mode in MODES:
        y = x["scenarios"][mode]
        a, c, k = ledger(y["candidate"], f"{mode}.candidate")
        f, fc, _ = ledger(y["fixed"], f"{mode}.fixed")
        full, _, _ = ledger(y["full_candidate"], f"{mode}.full_candidate")
        wait, wc, _ = ledger(y["wait"], f"{mode}.wait")
        if a["signals"] != matched or f["signals"] != matched or full["signals"] != n or wait["signals"] or wc != START:
            raise ValueError(f"{mode}: policy opportunity sets do not reconcile")
        r = number(y["random_median"], "cash")
        if r < 0 or count(y, "account_random_draws") < 1:
            raise ValueError(f"{mode}: invalid random benchmark")
        delta = c - r
        close(number(y, "cash_delta_vs_random_median"), delta, f"{mode}: wrong random comparison")
        # A componentwise random median is not a ledger. Do not reconcile it as one.
        z = y["per_opportunity_paired_diagnostic"]
        if count(z, "opportunities") != matched:
            raise ValueError(f"{mode}: diagnostic opportunity mismatch")
        b = count(z, "blocks")
        lo, hi = z["interval"]
        lo, hi = number({"v": lo}, "v"), number({"v": hi}, "v")
        if hi < lo or b > matched:
            raise ValueError(f"{mode}: malformed diagnostic interval")
        if c <= wc: reasons += [f"{mode}:NOT_ABOVE_WAIT"]
        if c <= fc: reasons += [f"{mode}:NOT_ABOVE_FIXED"]
        if delta <= 0: reasons += [f"{mode}:NOT_ABOVE_MATCHED_RANDOM"]
        if not a["buys"]: reasons += [f"{mode}:NO_EXECUTED_ENTRY"]
        elif Decimal(a["unknown"]) / a["buys"] > MAX_UNKNOWN_SHARE:
            reasons += [f"{mode}:UNKNOWN_SHARE_OVER_5_PERCENT"]
        if lo <= 0 <= hi: reasons += [f"{mode}:DIAGNOSTIC_INTERVAL_INCLUDES_ZERO"]
        if lo > 0 and b < 10: reasons += [f"{mode}:POSITIVE_INTERVAL_TOO_FEW_BLOCKS"]
        if k > 0 and c <= wc: reasons += [f"{mode}:POSITIVE_KNOWN_NOT_POSITIVE_ACCOUNT"]
        rows[mode] = {"candidate_cash": float(c), "known_pnl": float(k), "fixed_cash": float(fc),
                      "wait_cash": float(wc), "random_median_cash": float(r),
                      "cash_minus_random": float(delta), "unknown": a["unknown"],
                      "buys": a["buys"], "diagnostic_blocks": b,
                      "diagnostic_interval": [float(lo), float(hi)]}
        deltas.append(delta)
    if deltas[0] * deltas[1] < 0: reasons += ["CASH_ADVANTAGE_REVERSES_UNDER_STRESS"]
    return {"decision": "NO_GO", "coverage": {"matched": matched, "total": n},
            "scenarios": rows, "reasons": reasons}


def unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key: {k}")
        out[k] = v
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    try:
        raw = args.summary.read_bytes()
        result = audit(json.loads(raw, object_pairs_hook=unique))
        result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    except (OSError, KeyError, TypeError, ArithmeticError, ValueError) as err:
        print(json.dumps({"decision": "INVALID_NO_GO", "error": str(err)}))
        return 2
    print(json.dumps(result, indent=2))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
