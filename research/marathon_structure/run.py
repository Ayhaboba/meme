"""Fixed path/context policies on reuse-only archive proxies. Not a trading entry point."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from research.sequence_retrain import run as harness

PROTOCOL_PATH = Path(__file__).with_name("protocol.json")
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
MECHANISMS = tuple(PROTOCOL["mechanisms"])
CONTEXTS = tuple(PROTOCOL["contexts"])


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as out:
        json.dump(value, out, sort_keys=True, allow_nan=False, indent=2)
        out.write("\n")
    Path(out.name).replace(path)


def phase_features(row):
    """Only occupied, strictly earlier path steps; missing steps aren't zero quotes."""
    a = np.asarray(row.steps, dtype=np.float64)
    t = np.asarray(row.step_times)
    if a.shape[1] != 7:
        raise ValueError("unexpected archive features")
    prior = t < row.decision_time
    a, t = a[prior], t[prior]
    if not len(t):
        return np.full(25, np.nan), math.nan, math.nan, math.nan, 0., math.inf
    occupied = a[:, 6] > .5
    age = float(row.decision_time - t[occupied][-1]) if occupied.any() else math.inf
    if occupied.sum() < 3:
        return np.full(25, np.nan), math.nan, math.nan, math.nan, float(occupied.mean()), age
    prices, reserves = a[occupied, 4], a[occupied, 5]
    times = t[occupied]
    vol = np.expm1(a[occupied, 1])
    count = np.expm1(a[occupied, 0])
    buyers = np.expm1(a[occupied, 3])
    if (vol < 0).any() or (count < 1).any() or (np.diff(times) <= 0).any():
        raise ValueError("invalid occupied bins")
    inc = np.diff(prices)
    variation = np.abs(inc).sum()
    delta = float(prices[-1] - prices[0])
    efficiency = float(delta / max(variation, 1e-10))
    midpoint = len(prices) // 2
    older, newer = inc[:midpoint], inc[midpoint:]
    slopes = inc / np.diff(times)
    shock = int(np.argmin(inc))
    low = int(np.argmin(prices))
    pulse = int(np.argmax(vol))
    sign_changes = float(np.mean(np.sign(inc[1:]) != np.sign(inc[:-1])))
    before = len(a) // 2
    depth = float(np.expm1(reserves[-1]))
    recovered = float(max(0., prices[-1] - prices[shock + 1])) if inc[shock] < 0 else 0.
    breadth_first = float(np.sum(buyers[:midpoint]) / max(np.sum(vol[:midpoint]), .01))
    breadth_last = float(np.sum(buyers[midpoint:]) / max(np.sum(vol[midpoint:]), .01))
    lot_sol = .75 / 57.75
    x = np.asarray([
        np.mean(inc > 0),
        efficiency,
        slopes[midpoint:].mean()-slopes[:midpoint].mean(),
        prices[-1] - prices.max(),
        recovered if inc[shock] < 0 and shock < len(inc)-1 else math.nan,
        prices[-1] - 2*prices[midpoint] + prices[0],
        max(-10., min(10., inc[-1] / max(.002, np.mean(np.abs(inc[:-1]))))),
        np.mean(np.abs(older)) - np.mean(np.abs(newer)) if delta > 0 else math.nan,
        -sign_changes if delta > 0 else math.nan,
        (prices[-1]-prices[low]) / max(1, times[-1]-times[low]) if 0 < low < len(prices)-1 else math.nan,
        -age,
        occupied[before:].mean() - occupied[:before].mean(),
        -vol.max() / max(vol.sum(), .01),
        -np.max(np.abs(inc)) / max(variation, 1e-10),
        breadth_last-breadth_first,
        np.sum(count[pulse+1:]) / max(1, times[-1]-times[pulse]) if pulse < len(prices)-1 else math.nan,
        delta if reserves[-1] > reserves[0] else math.nan,
        math.nan, math.nan, math.nan, math.nan, math.nan, math.nan,
        delta - 2*lot_sol / max(depth, lot_sol),
        math.log1p(float(vol.mean()) / lot_sol) * efficiency,
    ], dtype=float)
    return x, depth, delta, recovered, float(occupied.mean()), age


def cohorts(rows, freeze=PROTOCOL):
    tr,va,te,_,_=harness.chronological_split(rows, freeze["train_cutoff"], freeze["validation_cutoff"])
    return tr,va,te


def feature_table(rows):
    path = [phase_features(r) for r in rows]
    x = np.asarray([a[0] for a in path])
    depth = np.asarray([a[1] for a in path])
    momentum = np.asarray([a[2] for a in path])
    recovery = np.asarray([a[3] for a in path])
    coverage = np.asarray([a[4] for a in path])
    age = np.asarray([a[5] for a in path])
    timelines = [r.decision_time for r in rows]
    peer_vol = np.full(len(rows), np.nan)
    for i, t in enumerate(timelines):
        lo = bisect_left(timelines,t-180)
        hi = bisect_left(timelines,t,lo=lo,hi=i)
        ix = np.flatnonzero(np.isfinite(momentum[lo:hi]))+lo
        if len(ix) < 20:
            continue
        p = momentum[ix]
        md = np.median(p)
        pv = np.median(np.abs(p))
        peer_vol[i] = pv
        x[i,17] = momentum[i] - md
        x[i,18] = x[i,1] - np.median(x[ix,1])
        x[i,19] = coverage[i] - np.median(coverage[ix])
        x[i,20] = recovery[i] - np.median(recovery[ix])
        x[i,21] = x[i,1] - md if md > 0. else math.nan
        x[i,22] = (momentum[i] - md) / max(np.percentile(p,75)-np.percentile(p,25),.01) if md < 0 else math.nan
    matching = [replace(r,depth_sol=float(d) if math.isfinite(d) else None) for r,d in zip(rows,depth,strict=True)]
    return matching,x,depth,peer_vol,coverage,age


def make_mask(name, table, hurdles):
    _,_,depth,peer,_,_ = table
    cp,cd = hurdles
    if name == "all":
        return np.ones(len(depth),dtype=bool)
    if name == "quiet_peer":
        return np.isfinite(peer) & (peer < cp)
    if name == "fast_peer":
        return np.isfinite(peer) & (peer >= cp)
    if name == "deep_path":
        return np.isfinite(depth) & (depth >= cd)
    raise ValueError(name)


def read_flags(path):
    flags={}
    with open(path) as raw:
        for line in raw:
            if not line.strip():
                continue
            row=json.loads(line)
            flags[row["id"]] = tuple(row.get(k) is True for k in ("entry_order_ambiguous", "exit_order_ambiguous"))
    return flags


def conservative_order_rows(rows, flags):
    out=[]
    for r in rows:
        enter,exit_=flags[r.id]
        if (r.status == "closed" and (enter or exit_)):
            # We can no longer certify that virtual close; reserve principal under stress.
            r=replace(r,status="unknown",net_return=None,exit_available=None,exit_time=None)
        out.append(r)
    return out


def evaluate(rows, selected, eligible, flags, seed, n_paths):
    usable=[r for r,use in zip(rows,eligible,strict=True) if use]
    if not selected <= {r.id for r in usable}:
        raise ValueError("selected outside predecision context")
    base=harness.run_account(usable,selected)
    stress=harness.run_account(usable,selected,PROTOCOL["adverse_drag_fraction"])
    ties=harness.run_account(conservative_order_rows(usable,flags),selected,PROTOCOL["adverse_drag_fraction"])
    control=harness.control(usable,selected,n_paths,seed) if selected else None
    strict=bool(control and control["alternative_rows"] and not control["strata_with_no_alternative"])
    pnl=base["priced_pnl_usd"]
    best=max(0,pnl-base["without_best_priced_pnl_usd"])
    stressed_pnl=stress["priced_pnl_usd"]
    stressed_best=max(0,stressed_pnl-stress["without_best_priced_pnl_usd"])
    after_best=base["free_usd"]-best
    stress_after_best=stress["free_usd"]-stressed_best
    candidate_positive=bool(strict and control and after_best>max(20,control["base"]["free_usd_p95"])
                            and stress_after_best>max(20,control["adverse"]["free_usd_p95"]) and ties["free_usd"]>20)
    return {"base":base,"adverse":stress,"ties_adverse":ties,"matched_random":control,"matched_strict":strict,
            "eligible":len(usable),"selected":len(selected),"eligible_non_signal":len(usable)-len(selected),
            "without_best_free_usd":after_best,"adverse_without_best_free_usd":stress_after_best,
            "passes_archive_screen_only":candidate_positive,
            "wait_free_usd":20,"promotion":False}


def run(corpus, output, ledger, random_paths=None):
    rows,rejects,source_sha=harness.load_records(corpus)
    if source_sha!=PROTOCOL["source_sha"]:
        raise ValueError("corpus not preregistered")
    flags=read_flags(corpus)
    tr,va,te=cohorts(rows)
    tr_,va_,te_=[feature_table(cohort) for cohort in (tr,va,te)]
    hurdles=(float(np.nanmedian(tr_[3])),float(np.nanmedian(tr_[2])))
    if not all(map(math.isfinite,hurdles)):
        raise ValueError("insufficient development data for preregistered contexts")
    n_paths=PROTOCOL["random_paths_per_control"] if random_paths is None else random_paths
    protocol_sha=sha256(PROTOCOL_PATH.read_bytes()).hexdigest()
    stats={"train_rows":len(tr),"validation_rows":len(va),"test_rows":len(te),"same_utc_day_validation_test":
           set(r.day for r in va)==set(r.day for r in te),"cutoffs":[PROTOCOL["train_cutoff"],PROTOCOL["validation_cutoff"]],
           "source_sha":source_sha,"protocol_sha":protocol_sha,"rejections":rejects,
           "train_peer_median_hurdle":hurdles[0],"train_depth_median_hurdle":hurdles[1],
           "validation_status":dict(Counter(r.status for r in va)),"test_status":dict(Counter(r.status for r in te)),
           "validation_peers_covered":int(np.isfinite(va_[3]).sum()),"test_peers_covered":int(np.isfinite(te_[3]).sum()),
           "test_due_to_next_second_missing":int(np.count_nonzero(te_[5]>1)),
           "archive_proxy_only":True,"paths_requested":n_paths,"specs_planned":len(MECHANISMS)*len(CONTEXTS),
           "distinct_base_mechanisms":len(MECHANISMS),"experiments":[]}
    with open(ledger,"w") as log:
        for i,k in enumerate(MECHANISMS):
            for j,name in enumerate(CONTEXTS):
                e={"experiment_id":f"struct.v1.{k}.{name}","mechanism_id":f"struct.v1.{k}",
                   "author":"structure","family":"path-regime-peer","kind":"hypothesis" if j==0 else "parameter_variant",
                   "source_sha":source_sha,"timestamp":datetime.now(timezone.utc).isoformat(),
                   "price_proof":"archive_proxy_only"}
                eligible_train=make_mask(name,tr_,hurdles)
                train_vals=tr_[1][:,i]
                support=int(np.sum(eligible_train & np.isfinite(train_vals)))
                e["train_support"]=support
                if support < PROTOCOL["min_train_support"]:
                    e.update(status="error",reason="too_few_train_eligible_scores",priced_n=0,matched_strict=False)
                else:
                    cutoff=float(np.quantile(train_vals[eligible_train & np.isfinite(train_vals)],PROTOCOL["score_quantile_fitted_on_july_only"]))
                    e["score_cutoff"]=cutoff
                    for cname,table in (("validation",va_),("test",te_)):
                        matching,x,*_=table
                        mv=make_mask(name,table,hurdles) & np.isfinite(x[:,i])
                        ix=np.flatnonzero(mv & (x[:,i]>cutoff))
                        selected={matching[z].id for z in ix}
                        seed=PROTOCOL["random_base_seed"]+10*i+j+(1000 if cname=="test" else 0)
                        e[cname]=evaluate(matching,selected,mv,flags,seed,n_paths)
                        if cname=="test":
                            e["prediction_sha"]=digest(ix.tolist())
                    e.update(status="scored",priced_n=e["test"]["base"]["counts"]["priced_exits"],
                             matched_strict=e["test"]["matched_strict"])
                    e["outcome_sha"]=digest(e["test"])
                    e["score_sha"]=digest({"key":k,"context":name,"cutoff":cutoff,"prediction_sha":e["prediction_sha"]})
                stats["experiments"].append(e)
                lean={key:value for key,value in e.items() if key not in {"validation","test"}}
                log.write(json.dumps(lean,sort_keys=True,allow_nan=False)+"\n")
                log.flush()
                if len(stats["experiments"])%10==0 or len(stats["experiments"])==stats["specs_planned"]:
                    write_json(output,stats)
    return stats


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("--out",required=True)
    p.add_argument("--ledger",required=True)
    args=p.parse_args()
    stats=run(args.corpus,args.out,args.ledger)
    print(json.dumps({k:v for k,v in stats.items() if k!="experiments"}))

if __name__=="__main__":
    main()
