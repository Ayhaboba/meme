"""Independent archive-only falsifiers; no trading or holdout adapter."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import random

import numpy as np

from research.sequence_retrain.run import (
    Baseline, STRESS_EXTRA_FRAC, chronological_split, control, load_records, run_account
)

FROZEN = {
    "source_sha": "17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e",
    "baseline_thresholds": [0.0, 0.9],
    "random_seed": 1942501,
    "bank_size": 200,
    "bank_replications": 40,
    "uniform_reference": 2000,
    "each_stratum": 1,
    "min_stratum": 100,
    "reference_quantile": .95,
    "relative_time_rule": "strict t-1; one immutable frozen source",
}


def strict_depth(row):
    """Previous occupied step, not the extractor's decision-bucket depth."""
    for p, t in zip(reversed(row.steps), reversed(row.step_times), strict=True):
        if t < row.decision_time and len(p) > 6 and p[6] == 1 and 0 < p[5] < 100:
            return math.expm1(p[5])
    return None


def support(rows, selected):
    group = defaultdict(list)
    for r in rows:
        group[r.matches()].append(r)
    picked = Counter(r.matches() for r in rows if r.id in selected)
    differing = sum(len(group[k]) - n for k, n in picked.items())
    if not selected:
        comparable = False
        why = "no_signals"
    elif differing == 0:
        comparable = False
        why = "no_alternatives"
    else:
        comparable = True
        why = None
    return {"has_alternatives": comparable, "reason": why, "alternative_rows": differing,
            "unique_selected": sum(picked.values()), "strata": len(picked)}


def changed_future_labels(row):
    """Price-label mutation only: must preserve all prediction inputs."""
    if row.net_return is None:
        return row
    return replace(row, net_return=-row.net_return,
                   label_ready_time=row.label_ready_time+1_000_000_000)


def spec_hash(spec):
    return sha256(json.dumps(spec,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def null_bank(rows, spec):
    """Demonstration: pure random timing, select the winner after seeing results.

    Independent bank/reference draws preserve group budgets. No inferential p-values;
    row outcomes inside a reused date are not presumed exchangeable.
    """
    strata = defaultdict(list)
    for r in rows:
        strata[r.matches()].append(r)
    eligible = [v for k,v in sorted(strata.items()) if len(v) >= spec["min_stratum"]]
    if not eligible or min(map(len,eligible)) <= spec["each_stratum"]:
        return {"error": "no substitutable strata"}
    rng = random.Random(spec["random_seed"])
    def path():
        chosen = [r for g in eligible for r in rng.sample(g,spec["each_stratum"])]
        chosen.sort(key=lambda r:(r.decision_time,r.id))
        return run_account(chosen,{r.id for r in chosen}, STRESS_EXTRA_FRAC)["free_usd"]
    reference = np.array([path() for _ in range(spec["uniform_reference"])])
    q = float(np.quantile(reference,spec["reference_quantile"]))
    experiment = np.array([path() for _ in range(spec["bank_size"]*spec["bank_replications"])])
    bank = experiment.reshape(spec["bank_replications"],spec["bank_size"])
    winners = bank.max(axis=1)
    return {
        "n_random_paths": len(reference)+len(experiment), "n_eligible_strata": len(eligible),
        "n_rows_across_eligible_strata": sum(map(len,eligible)),
        "signals_per_path": len(eligible)*spec["each_stratum"],
        "single_reference_median_free_usd": float(np.median(reference)),
        "single_reference_p95_free_usd": q,
        "fraction_individual_paths_strictly_over_reference_p95": float(np.mean(experiment>q)),
        "fraction_banks_with_winner_strictly_over_reference_p95": float(np.mean(winners>q)),
        "fraction_banks_with_winner_above_wait_20": float(np.mean(winners>20)),
        "best_of_bank_median_free_usd": float(np.median(winners)),
        "best_of_bank_max_free_usd": float(np.max(winners)),
        "interpretation": "hindsight selection from randomized policies; not tests of hypotheses or a statistical interval"
    }


def digest_ids(selected):
    return spec_hash(sorted(selected))


def exact_draw_audit(rows, selected):
    """Control plus explicit distinguishability; draw count is not evidence."""
    aux = support(rows,selected)
    if aux["has_alternatives"]:
        aux["paths"] = control(rows,selected,400,FROZEN["random_seed"])
    else:
        aux["paths"] = None
    return aux


def verify(corpus, manifest):
    path = Path(manifest)
    meta = json.loads(path.read_text())
    if meta["fresh_holdout"] is not False or meta["corpus_sha256"] != FROZEN["source_sha"]:
        raise ValueError("use only the frozen, previously studied archive, never the holdout")
    rows,rejects,digest = load_records(corpus)
    if digest!=FROZEN["source_sha"]:
        raise ValueError("unexpected archive digest")
    s=meta["split_meta"]
    train,valid,test,cv,ct = chronological_split(rows,s["validation"]["from_s"],s["test"]["from_s"])
    if [len(train),len(valid),len(test)] != [s[k]["decisions"] for k in ("train","validation","test")]:
        raise ValueError("frozen split size mismatch")
    past = [replace(r,depth_sol=strict_depth(r)) for r in test]
    baseline=Baseline().fit(train,cv)
    preds=baseline.predict(test)
    prior=[r.matches() for r in past]
    original=[r.matches() for r in test]
    altered=baseline.predict([changed_future_labels(r) for r in test])
    wait=set()
    a,b=FROZEN["baseline_thresholds"]
    selected={r.id for r,(e,p) in zip(test,preds,strict=True) if e>a and p>=b}
    # Explicitly invalid oracle: depends on future outcomes. This should make a
    # spectacular-looking result possible and is never a candidate or control.
    oracle={r.id for r in test if r.net_return is not None and r.net_return > 0}
    o=run_account(past,oracle)
    base=run_account(past,selected)
    stress=run_account(past,selected,STRESS_EXTRA_FRAC)
    return {
        "schema":"meme.marathon.validation.v1", "frozen_sha":spec_hash(FROZEN),
        "source_sha":digest, "counts":{"train":len(train),"valid":len(valid),"test":len(test),
            "test_utc_days":len({r.day for r in test}),"rejects":rejects},
        "qualifier":"already viewed one-day archive proxy; no causal P&L or promotion",
        "strict_past_depth":{"keys_changed":sum(x!=y for x,y in zip(prior,original,strict=True)),
             "strict_depth_missing":sum(r.depth_sol is None for r in past),
             "selected_past_support":exact_draw_audit(past,selected),
             "selected_original_support":exact_draw_audit(test,selected)},
        "label_flip_predictions_unchanged":bool(np.array_equal(preds,altered)),
        "base_frozen_threshold_selection_sha":digest_ids(selected),
        "wait":{"ledger":run_account(past,wait),"matched_control":exact_draw_audit(past,wait)},
        "baseline":{"base":base,"adverse":stress},
        "invalid_hindsight_oracle":{"detected_leak":True,"ledger":o},
        "researcher_choice_null":null_bank(past,FROZEN),
        "economic_promotion":False
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",required=True)
    p.add_argument("--manifest",required=True)
    p.add_argument("--out",type=Path)
    args=p.parse_args(argv)
    result=verify(args.corpus,args.manifest)
    result=json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(result)
    else:
        print(result,end="")


if __name__=="__main__":
    main()
