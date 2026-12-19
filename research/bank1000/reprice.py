"""Replay the frozen sequence labels at a new USD lot, never as observed fills."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from itertools import zip_longest
import json
from math import isclose, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from research.sequence_retrain import data, early_data

BASE_LOT = 0.75
LARGE_LOT = 37.5
BANK = 1000.0
BRIDGE_DIGESTS = {
    "augmented": "17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e",
}
CAPACITY_BLOCKER = "real_reserve_capacity_not_proved"
LOOKUP_BLOCKER = "archive_only_no_causal_quote"
SCENARIO = "repriced_virtual_snapshots_2s"


def round_trip(entry, out, lot, fees):
    """Continuous virtual-curve sizing with venue/slippage on both sides.

    min trade from actual lot; slope and price come from each unchanged
    snapshot. Does not use nominal/marginal return to scale the old P&L.
    """
    for state in (entry, out):
        if not isfinite(state[4]) or not isfinite(state[5]) or min(state[4], state[5]) <= 0:
            raise ValueError("invalid virtual quote state")
    us = fees["sol_usd"]
    venue, net, slip = (fees[k] for k in ("venue_fee_frac", "network_fee_sol", "slippage_frac"))
    sx, sy = entry[4], entry[4] / entry[5]
    if not isfinite(lot) or lot <= net * us:
        raise ValueError("lot must pay the entry network cost")
    ss = (lot / us - net) / (1 + venue)
    token = sy * ss / (sx + ss) * (1 - slip)
    ox, oy = out[4], out[4] / out[5]
    gross_sol = ox * token / (oy + token)
    value_usd = max(0., (gross_sol * (1 - venue) * (1 - slip) - net) * us)
    return dict(net_return=value_usd / lot - 1, entry_curve_impact=ss/(sx+ss),
                exit_curve_impact=token/(oy+token))


@contextmanager
def archive_capture(lot):
    """Add repricing fields via a scoped label hook in the frozen extractors.

    The extractors still determine opportunity discovery, deduplication,
    ordering, exact entry/exit windows and control labels. This CLI invocation
    is synchronous; modules are restored even if extraction fails.
    """
    original = data.outcome

    def capture(tape, t):
        old = original(tape, t)
        if old["status"] != "priced":
            return old
        entry = tape[bisect_left(tape, (old["entry_time"],))]
        out = tape[bisect_left(tape, (old["exit_time"],))]
        control = round_trip(entry, out, BASE_LOT, data.EXEC)["net_return"]
        if not isclose(control, old["net_return"], rel_tol=0, abs_tol=1e-12):
            raise ValueError("new sizing formula differs on base lot")
        return {**old, "_repricing": round_trip(entry, out, lot, data.EXEC)}
    with ExitStack() as stack:
        stack.enter_context(patch.object(data, "outcome", capture))
        stack.enter_context(patch.object(early_data, "outcome", capture))
        yield


def same_frozen_row(frozen, replayed):
    for key in frozen.keys() | (replayed.keys() - {"_repricing"}):
        a, b = frozen.get(key), replayed.get(key)
        if key == "net_return" and type(a) is float and type(b) is float:
            if not isclose(a, b, rel_tol=0, abs_tol=1e-12):
                return False
        elif a != b:
            return False
    return True


def stats_digest(c):
    return {str(k): v for k,v in sorted(c.items())}


def run(archive, corpus, manifest, output, output_manifest, parquet=None, lot=LARGE_LOT):
    """Regenerate and compare every source row against its frozen counterpart."""
    for x in (output, output_manifest):
        if x.exists():
            raise ValueError(f"output exists: {x}")
    if output.resolve() == output_manifest.resolve():
        raise ValueError("shared output and sidecar path")
    meta = json.loads(manifest.read_text())
    actual_hash = data.sha(corpus)
    if (actual_hash != meta.get("corpus_sha256") or data.sha(archive) != data.PIN
            or meta.get("fresh_holdout") is not False or meta.get("tier") != "archive_proxy"
            or meta.get("source_sha256") != data.PIN or meta.get("execution") != data.EXEC):
        raise ValueError("source archive, corpus and original contract must match")
    augmented = "supplemental_training" in meta
    if augmented != (parquet is not None):
        raise ValueError("specify the pinned Parquet only for a matching augmented corpus")
    if augmented and actual_hash != BRIDGE_DIGESTS["augmented"]:
        raise ValueError("frozen augmented corpus differs")
    if lot not in (BASE_LOT, LARGE_LOT):
        raise ValueError("this protocol fixes two lots only")
    matched = defaultdict(Counter)
    economics = defaultdict(Counter)
    use_copy = lot == BASE_LOT
    with TemporaryDirectory(prefix="meme-reprice-") as tmp, archive_capture(lot):
        root = Path(tmp)
        core, core_meta = root/"core.jsonl", root/"core.json"
        data.extract(archive, core, core_meta)
        replay = core
        if augmented:
            replay = root/"augmented.jsonl"
            early_data.run(parquet, archive, core, core_meta, replay, root/"augmented.json")
        with corpus.open("rb") as f, replay.open("rb") as s, (root/"result.jsonl").open("xb") as dest:
            for n, (raw, live) in enumerate(zip_longest(f,s), start=1):
                if raw is None or live is None:
                    raise ValueError("different frozen and regenerated universe lengths")
                original, regenerated = json.loads(raw), json.loads(live)
                if not same_frozen_row(original, regenerated):
                    delta = sorted(k for k in original if original.get(k) != regenerated.get(k))
                    raise ValueError(f"frozen row mismatch on line {n}, fields: {delta}")
                if original["size_usd"] != BASE_LOT or any(original[k]!=v for k,v in data.EXEC.items()):
                    raise ValueError("mixed frozen lot/fees")
                source, split, status = (original[k] for k in ("source","split","status"))
                for a in (source, split):
                    matched[a][status] += 1
                repriced = regenerated.pop("_repricing", None)
                if (repriced is not None) != (status == "priced"):
                    raise ValueError("invalid priced label from frozen replay")
                if repriced:
                    for a in (source, split):
                        economics[a]["priced_count"] += 1
                        economics[a]["old_net_sum"] += original["net_return"]
                        economics[a]["new_net_sum"] += repriced["net_return"]
                        economics[a]["old_positive"] += original["net_return"] > 0
                        economics[a]["new_positive"] += repriced["net_return"] > 0
                        economics[a]["entry_impact_sum"] += repriced["entry_curve_impact"]
                        economics[a]["exit_impact_sum"] += repriced["exit_curve_impact"]
                if use_copy:
                    dest.write(raw)
                    continue
                new = {**original, "size_usd": lot, "execution_scenario": SCENARIO,
                       "blockers": sorted(set(original["blockers"] + [CAPACITY_BLOCKER, LOOKUP_BLOCKER])),
                       "paper_virtual_only": True, "strict_quote_admitted": False,
                       "real_reserve_capacity": None,
                       "entry_curve_impact": None, "exit_curve_impact": None}
                if repriced:
                    new.update(repriced)
                dest.write((json.dumps(new, ensure_ascii=False, separators=(",", ":"),allow_nan=False)+"\n").encode())
        if not matched:
            raise ValueError("empty corpus")
        with (root/"result.jsonl").open("rb") as f, output.open("xb") as dest:
            from shutil import copyfileobj
            copyfileobj(f,dest)
    outmeta = {**meta, "corpus_sha256": data.sha(output), "source_corpus_sha256": actual_hash,
              "execution": {**data.EXEC,"size_usd":lot},
              "bank_reprice": dict(bank_usd=BANK, lot_usd=lot, row_count=sum(matched[x].total() for x in ("train","validation","test")),
                  strict_quote_admitted_count=0, price_labels_are_archive_counterfactuals=True,
                  original_parity=True, matched_status={k:stats_digest(v) for k,v in matched.items()},
                  economics={k:stats_digest(v) for k,v in economics.items()})}
    if not use_copy:
        outmeta["execution_scenario"] = SCENARIO
    if use_copy and outmeta["corpus_sha256"] != actual_hash:
        raise ValueError("unaltered baseline must be byte-identical")
    with output_manifest.open("x", encoding="utf-8") as file:
        json.dump(outmeta,file,indent=2,allow_nan=False)
        file.write("\n")
    return outmeta


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("archive","corpus","manifest","output","output-manifest"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--parquet",type=Path)
    parser.add_argument("--lot",type=float,choices=(BASE_LOT,LARGE_LOT),default=LARGE_LOT)
    print(json.dumps(run(**vars(parser.parse_args()))["bank_reprice"],indent=2))


if __name__ == "__main__":
    main()
