"""Refit the existing two frozen model banks in a separately sized paper account."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import warnings

from research.marathon_models import bank2, run as mb
from research.sequence_retrain import run as harness

INITIAL = 1000.
ORIGINAL = .75
SCALED = 37.5
PRE_LAB = ("id", "mint", "tier", "source", "venue", "decision_time", "depth_sol",
           "step_times", "steps")
OLD_SHA = "17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def mask_map(path):
    result = {}
    with path.open("rb") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["id"] in result:
                raise ValueError(f"{path.name}: duplicate opportunity")
            result[row["id"]] = sha256(json.dumps(
                [row.get(k) for k in PRE_LAB], separators=(",", ":"), allow_nan=False
            ).encode()).hexdigest()
    return result


def audit_pair(reference, scaled, stake, *, allow_subset):
    if digest(reference) != OLD_SHA:
        raise ValueError("unregistered original dataset")
    current = mask_map(scaled)
    orig = mask_map(reference)
    if not current or current.keys() - orig.keys():
        raise ValueError("scaled data has unregistered rows")
    if len(orig) != len(current) and not allow_subset:
        raise ValueError("loss of reference rows; allow only with a matched-cohort control")
    if any(v != orig[k] for k, v in current.items()):
        raise ValueError("paired inputs changed a causal feature, time or venue")
    if stake != SCALED:
        raise ValueError("unexpected scaled position")
    return current.keys()


def validate_scaled_manifest(path, mpath):
    metadata = json.loads(mpath.read_text())
    if metadata.get("corpus_sha256") != digest(path):
        raise ValueError("scaled manifest hash mismatch")
    if metadata.get("source_corpus_sha256") != OLD_SHA:
        raise ValueError("unregistered original provenance")
    if metadata.get("bank_reprice", {}).get("price_labels_are_archive_counterfactuals") is not True:
        raise ValueError("scaled data is not labeled archival counterfactual")
    if metadata.get("execution", {}).get("size_usd") != SCALED:
        raise ValueError("not a labeled $37.50 corpus")
    return metadata


def sized_armed(sim):
    a=sim["adverse"]; b=sim["base"]; c=sim["matched_random"]
    return (a["counts"]["priced_exits"] >= 3 and a["counts"]["unknown"] == 0
            and a["free_usd"] > sim["wait_free_usd"]
            and a["without_best_priced_pnl_usd"] > 0
            and sim["fully_matched_nonempty"]
            and a["free_usd"] > c["adverse"]["free_usd_median"]
            and b["free_usd"] > c["base"]["free_usd_median"])


@contextmanager
def execution_settings(size, initial=INITIAL):
    """Only alter evaluation values in this single-process research CLI."""
    before=(harness.INITIAL_USD, harness.LOT_USD, mb.armed)
    harness.INITIAL_USD, harness.LOT_USD, mb.armed = initial, size, sized_armed
    try:
        yield
    finally:
        harness.INITIAL_USD, harness.LOT_USD, mb.armed = before


def fit(corpus, outdir, size, banks, names, temp, label_origin):
    source_sha = digest(corpus)
    for name in banks:
        spec = mb.PREREG if name == "MB1" else mb.PREREG.with_name("prereg2.json")
        m = json.loads(spec.read_text())
        m.update(original_prereg_sha256=digest(spec), source_sha256=source_sha,
                 capital_usd=INITIAL, stake_usd=size, label_origin=label_origin)
        if m.get("arming"):
            m["arming"]=m["arming"].replace("free cash > 20", "free cash > 1000")
        override = temp/f"{name}-{size}.json"
        override.write_text(json.dumps(m, sort_keys=True, indent=2)+"\n")
        out = outdir/f"{name}-{size:.2f}.json"
        events = outdir/f"{name}-{size:.2f}.events.jsonl"
        with execution_settings(size):
            mb.run(SimpleNamespace(corpus=corpus, out=out, events=events, names=names),
                   prereg_file=override, evaluator=mb.method if name == "MB1" else bank2.method, bank_id=name)
        summary = json.loads(out.read_text())
        summary.update(initial_usd=INITIAL, stake_usd=size, label_origin=label_origin,
                       original_prereg_sha256=digest(spec), scenario="archive_proxy")
        mb.atomic(out, summary)


def write_subset(reference, dst, ids):
    with reference.open("rb") as f, dst.open("wb") as w:
        for line in f:
            if line.strip() and json.loads(line)["id"] in ids:
                w.write(line)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--scaled", type=Path)
    p.add_argument("--scaled-manifest", type=Path)
    p.add_argument("--allow-subset", action="store_true")
    p.add_argument("--only-scaled", action="store_true")
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--banks", nargs="+", choices=("MB1", "MB2"), default=["MB1","MB2"])
    p.add_argument("--names", nargs="+")
    a=p.parse_args(argv)
    if a.only_scaled and not a.scaled:
        p.error("--only-scaled requires --scaled")
    if bool(a.scaled) != bool(a.scaled_manifest):
        p.error("--scaled requires --scaled-manifest")
    if digest(a.reference)!=OLD_SHA:
        raise ValueError("unregistered original dataset")
    with TemporaryDirectory(prefix="meme-model-bank1000-") as t:
        temp=Path(t)
        corpus=a.reference
        if a.scaled:
            validate_scaled_manifest(a.scaled, a.scaled_manifest)
            ids=audit_pair(a.reference, a.scaled, SCALED, allow_subset=a.allow_subset)
            if len(ids) != len(mask_map(a.reference)):
                warnings.warn("Repriced coverage is smaller. Refitting control on the paired subset.")
                if a.only_scaled:
                    raise ValueError("paired subset requires re-running the control in the same command")
                corpus=temp/"matched-reference.jsonl"
                write_subset(a.reference,corpus,ids)
        if not a.only_scaled:
            fit(corpus,a.outdir,ORIGINAL,a.banks,a.names,temp,"original archival outcomes")
        if a.scaled:
            fit(a.scaled,a.outdir,SCALED,a.banks,a.names,temp,"recomputed archival outcomes")


if __name__=="__main__":
    main()
