"""Reconcile after observation. All requests are finalized; no trading methods."""

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .observe import FEE, FINAL, GLOBAL, PLAN, TX, fetch, pda, write

NS = 10**9


def read_run(folder):
    meta = json.loads((folder / "panel.json").read_text())
    if meta["protocol"] != PLAN:
        raise ValueError("protocol changed")
    selected = {}
    for block in meta["blocks"]:
        for row in block["rows"]:
            selected.setdefault(row["mint"], dict(row, count=0))
            selected[row["mint"]]["count"] += 1
    if list(selected.values())[: PLAN["max_panel"]] != meta["panel"]:
        raise ValueError("panel differs from pre-entry discovery")
    keys = [GLOBAL, FEE]
    for r in meta["panel"]:
        if pda(r["mint"]) != r["curve"]:
            raise ValueError("invalid curve address")
        keys.extend([r["curve"], r["mint"]])
    if keys != meta["keys"]:
        raise ValueError("account order changed")
    with gzip.open(folder / "samples.jsonl.gz", "rt") as f:
        samples = [json.loads(line) for line in f]
    if sorted(s["number"] for s in samples) != list(
        range(int(PLAN["probe_end_s"] / PLAN["period_s"]) + 1)
    ):
        raise ValueError("truncated sample log")
    if any(
        s["clock"] != meta["clock"]
        or ("accounts" in s and len(s["accounts"]) != len(keys))
        for s in samples
    ):
        raise ValueError("clock or panel mismatch")
    if [s["published"] for s in samples] != sorted(s["published"] for s in samples):
        raise ValueError("non-monotone publication")
    return meta, samples


def fresh(s, meta):
    return (
        "accounts" in s
        and s["clock"] == meta["clock"]
        and meta["start"]
        <= s["sent"]
        <= s["received"]
        <= s["decoded"]
        <= s["published"]
        and s["published"] - s["sent"] <= PLAN["max_rpc_s"] * NS
    )


def admission(meta, samples):
    for s in samples:
        if (
            fresh(s, meta)
            and s["sent"] >= meta["start"] + PLAN["entry_wait_s"] * NS
            and s["published"] < meta["start"] + PLAN["entry_deadline_s"] * NS
            and s["slot"] > max(b["slot"] for b in meta["blocks"])
        ):
            return s
    return None


def shortlist(rows, start, h):
    # A missing receipt is not a license to skip to the next price.
    possible = [
        r
        for r in rows
        if r["err"] is None
        and r["blockTime"] is not None
        and start + h <= r["blockTime"] < start + h + PLAN["window_s"]
    ]
    first = min((r["slot"] for r in possible), default=None)
    return [r for r in possible if r["slot"] == first]


def collect(folder):
    meta, samples = read_run(folder)
    entry = admission(meta, samples)
    slots = sorted({s["slot"] for s in samples if fresh(s, meta)})
    ref, _, ref_sha = fetch("getSlot", [FINAL])
    if not ref or (slots and ref < slots[-1]):
        raise ValueError("no finalized watermark, retry reconciliation")

    def get(job):
        method, params = job
        value, _, sha = fetch(method, params)
        return {"result": value, "evidence": sha}

    with ThreadPoolExecutor(3) as pool:

        def many(method, targets, config):
            requests = [(method, [t, config]) for t in targets]
            return dict(zip(map(str, targets), pool.map(get, requests)))

        history = many(
            "getSignaturesForAddress",
            [p["curve"] for p in meta["panel"]],
            dict(FINAL, limit=PLAN["max_history"], minContextSlot=ref),
        )
        print(
            "History",
            sum(r["result"] is not None for r in history.values()),
            flush=True,
        )
        headers = many(
            "getBlock",
            sorted(set(slots + [ref])),
            dict(FINAL, rewards=False, transactionDetails="none"),
        )
        first = entry and headers[str(entry["slot"])]["result"]
        wanted = set()
        if first and first.get("blockTime") is not None:
            for hist in history.values():
                for h in PLAN["horizons_s"]:
                    rows = shortlist(hist["result"] or [], first["blockTime"], h)
                    if len(rows) == 1:
                        wanted.add(rows[0]["signature"])
        print("Headers", len(headers), "receipts needed", len(wanted), flush=True)
        receipts = many("getTransaction", sorted(wanted), TX)
    write(
        folder / "evidence.json",
        {
            "watermark": ref,
            "watermark_sha": ref_sha,
            "history": history,
            "headers": headers,
            "receipts": receipts,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    collect(parser.parse_args().folder)
