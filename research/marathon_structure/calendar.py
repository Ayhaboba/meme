"""Chronological July dispatch sensitivity, on development data only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
import random

import numpy as np

from research.marathon_structure import run as structure
from research.marathon_structure import sparse
from research.sequence_retrain import run as harness

SPEC_PATH=Path(__file__).with_name("calendar_protocol.json")
SPEC=json.loads(SPEC_PATH.read_text())
CONFIGS=tuple(SPEC["dispatch_policies"])
AMENDMENT_PATH=Path(__file__).with_name("calendar_amendment.json")
AMENDMENT=json.loads(AMENDMENT_PATH.read_text())


def order(rows):
    return sorted(rows,key=lambda r:(r.decision_time,r.id))


def dispatch(raw,name,d_median):
    """State is adapted only to previously observed raw candidate groups."""
    if name not in CONFIGS:
        raise ValueError(f"unknown dispatch policy: {name}")
    if name=="anchor":
        return order(raw)
    accepted=[]
    previous_group=None
    last_until=None
    previous_accept_bucket=None
    accepted_times=deque()
    raw_recent=deque()
    events_since=100
    unique_counter=0
    pause_until=-1
    for t,group in groupby(order(raw),key=lambda r:r.decision_time):
        batch=list(group)
        events_since+=len(batch)
        while accepted_times and accepted_times[0] <= t-20:
            accepted_times.popleft()
        while raw_recent and raw_recent[0] <= t-10:
            raw_recent.popleft()
        if len(batch)>1 and name=="pulse_pause":
            pause_until=t+9
        if len(batch)==1:
            unique_counter+=1
            r=batch[0]
            enabled={
                "cooldown_8":last_until is None or t>=last_until,
                "cooldown_depth":last_until is None or t>=last_until,
                "skip_events_4":events_since>4,
                "ties_wait":True,
                "confirm_two": previous_group is not None and 0<t-previous_group<=12,
                "episode_start":previous_group is None or t-previous_group>=15,
                "bucket_10":previous_accept_bucket != t//10,
                "rolling_two20":len(accepted_times)<2,
                "pulse_pause":t>pause_until,
                "burst_veto":len(raw_recent)<3,
                "alternating_demand":unique_counter%2==1,
            }[name]
            if enabled:
                accepted.append(r)
                accepted_times.append(t)
                previous_accept_bucket=t//10
                events_since=0
                lag=8 if name=="cooldown_8" else 4 if (r.depth_sol or 0.)>=d_median else 12
                last_until=t+lag
        previous_group=t
        raw_recent.extend([t]*len(batch))
    return accepted


def summarize_account(chosen, flags):
    ids={r.id for r in chosen}
    cash=harness.run_account(chosen,ids)
    adverse=harness.run_account(chosen,ids,structure.PROTOCOL["adverse_drag_fraction"])
    pessimistic=harness.run_account(structure.conservative_order_rows(chosen,flags),ids,structure.PROTOCOL["adverse_drag_fraction"])
    best=max(0.,cash["priced_pnl_usd"]-cash["without_best_priced_pnl_usd"])
    stress_best=max(0.,adverse["priced_pnl_usd"]-adverse["without_best_priced_pnl_usd"])
    return {"base":cash,"adverse":adverse,"tie_adverse":pessimistic,
            "without_best_free":cash["free_usd"]-best,
            "adverse_without_best_free":adverse["free_usd"]-stress_best}


def matched_raw(support, raw,seed, paths):
    chosen_counts=Counter(r.matches() for r in raw)
    groups=defaultdict(list)
    for r in support:
        groups[r.matches()].append(r)
    if not raw:
        return [],False,0
    keys=sorted(chosen_counts)
    rng=random.Random(seed)
    outs=[]
    for _ in range(paths):
        draw=[]
        for key in keys:
            draw.extend(rng.sample(groups[key],chosen_counts[key]))
        outs.append(draw)
    strict=all(len(groups[k])>chosen_counts[k] for k in keys)
    return outs,strict,sum(len(groups[k])-chosen_counts[k] for k in keys)


def stats(v):
    a=np.asarray(v,dtype=float)
    return {"median":float(np.median(a)),"p05":float(np.quantile(a,.05)),"p95":float(np.quantile(a,.95))}


def intraday_contract(r):
    midnight=(r.day+1)*86400
    return r.decision_time+AMENDMENT["max_contract_seconds"] < midnight


def prepared_folds(rows):
    tr,_,_=structure.cohorts(rows)
    by_day=defaultdict(list)
    for r in tr:
        by_day[r.day].append(r)
    chronological=sorted(by_day.items())
    dates=SPEC["folds_utc"]
    days={int(datetime.fromisoformat(d+"T00:00:00+00:00").timestamp())//86400 for d in dates}
    all_training=[]
    folds=[]
    for day,raw in chronological:
        table=sparse.local_table(raw)
        marks=table[1]
        depths=table[2]
        if day in days:
            past=np.concatenate([f[0] for f in all_training])
            past_depths=np.concatenate([f[1] for f in all_training])
            m=float(np.nanmedian(past_depths))
            if not math.isfinite(m):
                raise ValueError("no prior available quote reserve for fold")
            within_day=np.asarray([intraday_contract(r) for r in table[0]],dtype=bool)
            guarded=[r for r,use in zip(table[0],within_day,strict=True) if use]
            folds.append((day,guarded,marks[within_day],past,m,int(np.count_nonzero(~within_day))))
        all_training.append((marks,depths))
    if len(folds)!=len(dates):
        raise ValueError("missing preregistered day")
    return folds


def run(corpus,output,ledger):
    rows,rejects,source_sha=harness.load_records(corpus)
    if source_sha!=SPEC["source_sha"]:
        raise ValueError("corpus not preregistered")
    flags=structure.read_flags(corpus)
    folds=prepared_folds(rows)
    out={"source_sha":source_sha,"protocol_sha":sha256(SPEC_PATH.read_bytes()).hexdigest(),"amendment_sha":sha256(AMENDMENT_PATH.read_bytes()).hexdigest(),"rejections":rejects,
         "folds":[{"utc_day":harness.iso_day(day*86400),"scoring_rows":len(matching),"earlier_rows":len(past),"quarantined_midnight":quarantined}
                  for day,matching,marks,past,m,quarantined in folds],
         "planned":len(CONFIGS)*len(SPEC["signal_mechanisms"]),"archive_only":True,"promote":False,"experiments":[]}
    with open(ledger,"w") as log:
        for i,k in enumerate(SPEC["signal_mechanisms"]):
            if k!=list(sparse.SPEC["mechanisms"])[i]:
                raise ValueError("manifest predictor semantics changed")
            prereg=[]
            for fi,(day,matching,marks,past,m,quarantined) in enumerate(folds):
                vals=past[:,i]
                avail=vals[np.isfinite(vals)]
                if len(avail)<SPEC["min_support"]:
                    prereg.append({"day":harness.iso_day(day*86400),"support":len(avail),"blocked":"too_few_fold_training_scores"})
                    continue
                x=marks[:,i]
                support=[r for r,z in zip(matching,x,strict=True) if math.isfinite(z)]
                q=float(np.quantile(avail,SPEC["quantile"]))
                raw=[r for r,z in zip(matching,x,strict=True) if math.isfinite(z) and z>q]
                paths,strict,alternatives=matched_raw(support,raw,SPEC["seed"]+i*10+fi,SPEC["matched_paths_per_policy_fold"])
                prereg.append({"raw":raw,"paths":paths,"strict":strict,"alternatives":alternatives,
                               "m":m,"q":q,"day":harness.iso_day(day*86400),"eligible":len(support),"train_support":len(avail)})
            for j,name in enumerate(CONFIGS):
                e={"experiment_id":f"struct.v3.{k}.{name}","mechanism_id":f"struct.v3.dispatch.{name}",
                   "timestamp":datetime.now(timezone.utc).isoformat(),"author":"structure","family":"calendar-forward-dispatch",
                   "kind":"hypothesis" if i==0 and j!=0 else "parameter_variant","source_sha":source_sha,
                   "price_proof":"archive_proxy_only","fold_results":[]}
                selected_ids=[]
                for spec in prereg:
                    if "blocked" in spec:
                        e["fold_results"].append(spec)
                        continue
                    chosen=dispatch(spec["raw"],name,spec["m"])
                    selected_ids.append([r.id for r in chosen])
                    a=summarize_account(chosen,flags)
                    p=None
                    if spec["paths"]:
                        ppaths=[summarize_account(dispatch(p,name,spec["m"]),flags) for p in spec["paths"]]
                        p={key:stats([x[key]["free_usd"] for x in ppaths]) for key in ("base","adverse","tie_adverse")}
                        p["dispatched_median"]=float(np.median([x["base"]["counts"]["signals"] for x in ppaths]))
                        p["attempts_median"]=float(np.median([x["base"]["counts"]["attempts"] for x in ppaths]))
                    e["fold_results"].append({"day":spec["day"],"eligible":spec["eligible"],"train_support":spec["train_support"],
                        "q":spec["q"],"predispatch":len(spec["raw"]),"dispatched":len(chosen),
                        "strict":spec["strict"],"alternative_rows":spec["alternatives"],"candidate":a,"random":p})
                ready=[f for f in e["fold_results"] if "blocked" not in f]
                active=[f for f in ready if f["dispatched"]]
                if ready:
                    e.update(status="scored",folds_scored=len(ready),folds_active=len(active),
                             priced_n=sum(f["candidate"]["base"]["counts"]["priced_exits"] for f in ready),
                             matched_strict=bool(active and all(f["strict"] for f in active)),
                             prediction_sha=structure.digest(selected_ids),
                             outcome_sha=structure.digest(e["fold_results"]))
                    e["score_sha"]=structure.digest({"id":e["experiment_id"],"mask":e["prediction_sha"],
                        "cutoffs":[f["q"] for f in ready]})
                else:
                    e.update(status="error",priced_n=0,matched_strict=False,reason="no_supported_folds")
                out["experiments"].append(e)
                lean={key:value for key,value in e.items() if key!="fold_results"}
                log.write(json.dumps(lean,sort_keys=True,allow_nan=False)+"\n")
                log.flush()
                if len(out["experiments"])%12==0 or len(out["experiments"])==out["planned"]:
                    structure.write_json(output,out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("--out",required=True)
    p.add_argument("--ledger",required=True)
    a=p.parse_args()
    print({k:v for k,v in run(a.corpus,a.out,a.ledger).items() if k!="experiments"})
