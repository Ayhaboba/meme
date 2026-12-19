"""Deterministic offline replay. python -m research.quiet_exit.report RAW NEW_OUTPUT"""

import argparse
import csv
import json
import platform
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import solders

from .compare import compare, controls
from .evidence import fresh, read_run
from .observe import HERE, PLAN, digest, write
from .reconcile import load_evidence

USD = PLAN["usd_per_sol"] / 10**9


def ratio(a, b):
    return a / b if b else None


def summary(rows):
    n = len(rows)
    groups = {k: [r for r in rows if r["activity"] == k] for k in ("low", "high")}
    covered = {
        k: ratio(sum(r["b"] != "?" for r in v), len(v))
        for k, v in dict(groups, all=rows).items()
    }
    mat = {
        a: {b: sum(r["a"] == a and r["b"] == b for r in rows) for b in "10?"}
        for a in "01?"
    }
    quiet = sum(mat["0"].values())
    positive, missing = mat["0"]["1"], mat["0"]["?"]
    pairs = [r for r in rows if r["a_net"] is not None and r["b_net"] is not None]
    delta = sum(r["b_net"] - r["a_net"] for r in pairs)
    out = {
        "n": n,
        "matrix": mat,
        "coverage": covered,
        "strata": {k: len(v) for k, v in groups.items()},
        "coverage_pass": (covered["all"] or 0) >= PLAN["coverage_overall"]
        and all((covered[k] or 0) >= PLAN["coverage_by_activity"] for k in groups),
        "quiet_n": quiet,
        "quiet_priced": positive,
        "quiet_net_lamports": sum(
            r["b_net"] for r in rows if r["a"] == "0" and r["b"] == "1"
        )
        if positive
        else None,
        "quiet_negative": sum(
            r["a"] == "0" and r["b"] == "1" and r["b_net"] < 0 for r in rows
        ),
        "lower": ratio(positive, quiet),
        "upper": ratio(positive + missing, quiet),
        "pairs": len(pairs),
        "paired_delta_lamports": delta if pairs else None,
        "paired_delta_mean_usd": ratio(delta * USD, len(pairs)),
    }
    for k in ("a", "b"):
        known = [r[k + "_net"] for r in rows if r[k + "_net"] is not None]
        open_n = n - len(known)
        exposed = sum(r["debit"] for r in rows if r[k + "_net"] is None)
        # Stress missing liquidation values from zero proceeds to recovered debit.
        out[k + "_stress"] = {
            "unpriced": open_n,
            "priced": len(known),
            "mean_low_usd": ratio((sum(known) - exposed) * USD, n),
            "mean_high_usd": ratio(sum(known) * USD, n),
            "width_usd": ratio(exposed * USD, n),
        }
        strict = [r for r in rows if r["strict"]]
        if len(strict) > 1:
            raise ValueError("simultaneous use of capital")
        value = strict[0][k + "_net"] if strict else None
        out[k + "_ledger"] = {
            "status": "priced"
            if value is not None
            else ("locked" if strict else "no_entry"),
            "id": strict[0]["id"] if strict else None,
            "net_lamports": value,
            "free_usd": PLAN["account_usd"]
            + USD * (value if value is not None else -sum(r["debit"] for r in strict)),
        }
    return out


def parquet(path, rows, schema):
    # Fixed types even for an all-unknown or no-entry run.
    with duckdb.connect(config={"threads": 1}) as db:
        fields = dict(schema)
        for row in rows:
            for k, v in row.items():
                if v is not None:
                    fields.setdefault(
                        k, {int: "BIGINT", bool: "BOOLEAN", str: "VARCHAR"}[type(v)]
                    )
        cols = sorted(fields)
        if any(not c.isidentifier() for c in cols):
            raise ValueError("invalid column")
        db.execute(
            "CREATE TABLE result ("
            + ", ".join(f'"{c}" {fields[c]}' for c in cols)
            + ")"
        )
        if rows:
            db.executemany(
                "INSERT INTO result VALUES (" + ",".join("?" for c in cols) + ")",
                [[r.get(c) for c in cols] for r in rows],
            )
        db.execute("COPY result TO ? (FORMAT PARQUET)", [str(path)])


def replay(folder, output):
    meta, samples = read_run(folder)
    ev = load_evidence(folder)
    checks = meta["checks"]["lamports"]
    if (
        checks["sell_after_venue_lamports"],
        checks["sell_gross_lamports"],
        checks["buy_principal_lamports"],
    ) != (975306, 987652, 987653):
        raise ValueError("unverified parity control")
    decisions, outcomes = compare(meta, samples, ev)
    verified = controls(meta, samples, ev, decisions, outcomes)
    output.mkdir(parents=True, exist_ok=False)
    parquet(
        output / "decisions.parquet",
        decisions,
        {
            "id": "BIGINT",
            "reason": "VARCHAR",
            "admitted": "BOOLEAN",
            "strict": "BOOLEAN",
            "qty": "BIGINT",
            "debit": "BIGINT",
        },
    )
    parquet(
        output / "outcomes.parquet",
        outcomes,
        {
            "id": "BIGINT",
            "h": "BIGINT",
            "a": "VARCHAR",
            "b": "VARCHAR",
            "a_reason": "VARCHAR",
            "b_reason": "VARCHAR",
            "a_net": "BIGINT",
            "b_net": "BIGINT",
            "own_net": "BIGINT",
            "qty": "BIGINT",
            "strict": "BOOLEAN",
        },
    )
    utc = datetime.fromtimestamp(meta["utc_ns"] / 10**9, UTC)
    daily = []
    summaries = {}
    for h in PLAN["horizons_s"]:
        rows = [r for r in outcomes if r["h"] == h]
        s = summaries[str(h)] = summary(rows)
        paired = [r for r in rows if None not in (r["a_net"], r["b_net"])]
        daily.append(
            {
                "entry_batch_utc": utc.date().isoformat(),
                "h": h,
                "n": s["n"],
                "pairs": s["pairs"],
                "paired_a_lamports": sum(r["a_net"] for r in paired)
                if paired
                else None,
                "paired_b_lamports": sum(r["b_net"] for r in paired)
                if paired
                else None,
                "delta_lamports": s["paired_delta_lamports"],
                "quiet": s["quiet_n"],
                "lower": s["lower"],
                "upper": s["upper"],
                "coverage": s["coverage"]["all"],
            }
        )
    with (output / "daily.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=daily[0])
        writer.writeheader()
        writer.writerows(daily)
    inputs = {
        n: digest((folder / n).read_bytes())
        for n in ("panel.json", "samples.jsonl.gz", "evidence.json")
    }
    if (folder / "retry.json").exists():
        inputs["retry.json"] = digest((folder / "retry.json").read_bytes())
    sources = [
        *HERE.glob("*.py"),
        HERE / "protocol.json",
        HERE.parent / "quote_validity" / "quote.py",
        HERE.parent / "quote_validity" / "verify_archived.py",
        HERE.parent / "sol_provenance" / "prove_quote.py",
        HERE.parent / "causal_clock" / "live.py",
    ]
    manifest = {
        "protocol": PLAN,
        "input_sha256": inputs,
        "started_utc": utc.isoformat(),
        "source_sha256": {
            str(p.relative_to(HERE.parent.parent)): digest(p.read_bytes())
            for p in sources
        },
        "python": platform.python_version(),
        "duckdb": duckdb.__version__,
        "solders": solders.__version__,
        "commitment": "finalized",
        "clock": meta["clock"],
        "checks": meta["checks"],
        "polls": len(samples),
        "fresh": sum(fresh(s, meta) for s in samples),
        "panel": len(decisions),
        "watermark": ev["watermark"],
        "results": summaries,
        "receipt_checks": verified,
        "output_sha256": {p.name: digest(p.read_bytes()) for p in output.iterdir()},
    }
    write(output / "manifest.json", manifest)
    print(json.dumps(summaries[str(PLAN["primary_s"])], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    replay(args.folder, args.output)
