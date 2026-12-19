"""Reproducible, source-pinned offline comparison. Never executes an order."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits

from research.qrf_entry.run import scenario_y
from research.sequence_retrain import run as harness
from .models import HEADS, predictions, prior_depth, sequence

PREREG = Path(__file__).with_name("prereg.json")
SEED = 37201


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def descriptor_hash(i):
    return sha256(json.dumps(i,sort_keys=True,allow_nan=False,separators=(",",":")).encode()).hexdigest()


def array_hash(a):
    return sha256(np.asarray(a,dtype="<f8").tobytes()).hexdigest()


def load(corpus, prereg):
    rows, skipped, digest = harness.load_records(corpus)
    if digest!=prereg["source_sha256"]:
        raise ValueError(f"unregistered source, got {digest!r}")
    if {r.venue for r in rows}!={"pumpfun_sol_archive_tag"}:
        raise ValueError("unregistered or mixed venue")
    # Match on last occupied strictly prior reserve, not decision-bin reserve.
    rows=[replace(r,depth_sol=prior_depth(r)) for r in rows]
    train, valid, test, v, t = harness.chronological_split(rows,*prereg["split"])
    b=prereg["maturity_embargo_s"]
    for phase, cutoff in ((train,v),(valid,t)):
        if any(r.label_ready_time is not None and r.label_ready_time>r.decision_time+b for r in phase):
            raise ValueError("frozen embargo cannot cover label maturation")
    tr=[r for r in train if r.decision_time+b<v]
    va=[r for r in valid if r.decision_time+b<t]
    if set(x.mint for x in tr)&set(x.mint for x in test+va) or set(x.mint for x in va)&set(x.mint for x in test):
        raise ValueError("cross-phase mint leakage")
    return tr,va,test,digest,skipped,{"train":len(train)-len(tr),"validation":len(valid)-len(va)}


def targets(rows, costs, *, cutoff=None):
    out=[]
    for r in rows:
        if cutoff is not None and not harness.confirmed_before(r, cutoff):
            out.append((np.nan,np.nan,np.nan))
            continue
        if r.label_ready_time is None:
            out.append((np.nan,np.nan,np.nan))
            continue
        out.append((r.net_return if r.net_return is not None else np.nan,
                    float(r.exit_available) if r.exit_available is not None else np.nan,
                    scenario_y(r,costs)))
    return np.asarray(out,dtype=np.float64)


def describe_scores(y,p,*,median=False):
    available=np.isfinite(y[:,1]); priced=np.isfinite(y[:,0]); joint=np.isfinite(y[:,2])
    return {"n_priced":int(priced.sum()),"n_conditional_availability":int(available.sum()),
            "n_joint_matured":int(joint.sum()),
            "priced_mae":float(np.abs(y[priced,0]-p[priced,0]).mean()) if priced.any() else None,
            "availability_brier":None if median or not available.any() else float(np.square(y[available,1]-p[available,1]).mean()),
            "joint_mae_usd":float(np.abs(y[joint,2]-p[joint,2]).mean()) if joint.any() else None,
            "joint_score_summary_usd":{"min":float(p[:,2].min()), "median":float(np.median(p[:,2])), "max":float(p[:,2].max())},
            "positive_priced_output":int(np.count_nonzero(p[:,0]>0)),
            "above_availability_gate":None if median else int(np.count_nonzero(p[:,1]>=.75)),
            "positive_joint_output":int(np.count_nonzero(p[:,2]>0))}


def preliminary(rows, scores, *, decision_capable=True):
    if not decision_capable:
        return set()
    return {r.id for r, p in zip(rows,scores,strict=True) if p[0]>0 and p[1]>=.75 and p[2]>0}


def simul(rows, ids, n, seed, cost):
    base=harness.run_account(rows,ids)
    adverse=harness.run_account(rows,ids,cost)
    ctrl=harness.control(rows,ids,n,seed) if ids else None
    comparable=bool(ctrl and ctrl["alternative_rows"]>0 and ctrl["strata_with_no_alternative"]==0)
    return {"base":base,"adverse":adverse,"matched_random":ctrl,
            "fully_matched_nonempty":comparable,"wait_free_usd":harness.INITIAL_USD}


def armed(sim):
    a=sim["adverse"]; b=sim["base"]; c=sim["matched_random"]
    return (a["counts"]["priced_exits"]>=3 and a["counts"]["unknown"]==0
        and a["free_usd"]>20 and a["without_best_priced_pnl_usd"]>0
        and sim["fully_matched_nonempty"]
        and a["free_usd"]>c["adverse"]["free_usd_median"]
        and b["free_usd"]>c["base"]["free_usd_median"])


def atomic(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_name(path.name+".part")
    t.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2)+"\n")
    t.replace(path)


def event(path, state, model, phase, **extra):
    name, family, candidate = model
    row={"author":"models","experiment_id":state["bank_id"]+"."+name,"mechanism_id":name,
         "family":family,"kind":"model" if candidate else "validation","status":phase,
         "timestamp":utc_now(),"source_sha":state["source_sha256"],"priced_n":0,
         "matched_strict":False,"prereg_sha":state["prereg_sha256"],**extra}
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
        f.flush()


def method(name, xtr,ytr,xev, trainrows,vrows,trows,yv,yt,prereg):
    begin=time.monotonic()
    p,warn=predictions(name,xtr,ytr,xev,prereg["seed"])
    return evaluate_predictions(name,p,warn,vrows,trows,yv,yt,prereg,begin,loc_only=(name=="lad"))


def evaluate_predictions(name,p,warn,vrows,trows,yv,yt,prereg,begin,*,loc_only=False):
    if p.shape!=(len(yv)+len(yt),3) or not np.isfinite(p).all():
        raise ValueError("invalid fit output")
    pv,pt=p[:len(yv)],p[len(yv):]
    v_ids=preliminary(vrows,pv,decision_capable=not loc_only)
    t_ids=preliminary(trows,pt,decision_capable=not loc_only)
    n=prereg["random_paths"]; seed=prereg["seed"]
    cost=prereg["additional_adverse_cost_fraction"]
    v_sim=simul(vrows,v_ids,n,seed,cost)
    launch=armed(v_sim)
    shadow=simul(trows,t_ids,n,seed,cost)
    return {"algorithm":name,"validation_priced":describe_scores(yv,pv,median=loc_only),
            "outer_priced":describe_scores(yt,pt,median=loc_only),
            "validation_policy_gate":v_sim,"outer_shadow_fixed_formula":shadow,
            "frozen_policy":"fixed_formula" if launch else "WAIT",
            "outer_frozen_policy":shadow if launch else simul(trows,set(),n,seed,cost),
            "shadow_account_is_not_policy_when_unarmed":not launch,
            "fit_warnings":warn,"elapsed_s":round(time.monotonic()-begin,3),
            "prediction_sha":array_hash(p),"outcome_sha":array_hash(np.concatenate((yv,yt)))}


def run(args, *, prereg_file=PREREG, evaluator=method, bank_id="MB1"):
    with threadpool_limits(limits=1):
        return _run(args, prereg_file, evaluator, bank_id)


def _run(args, prereg_file, evaluator, bank_id):
    prereg=json.loads(prereg_file.read_text())
    rows,valid,test,digest,skipped,embargo=load(args.corpus,prereg)
    costs=prereg["additional_adverse_cost_fraction"]
    x=sequence(rows); xe=sequence(valid+test)
    yt=targets(test,costs); yv=targets(valid,costs,cutoff=prereg["split"][1])
    y=targets(rows,costs,cutoff=prereg["split"][0])
    state={"schema":prereg["schema"],"scope":"historical proxy only; no confirmatory inference","prereg_sha256":sha256(prereg_file.read_bytes()).hexdigest(),"bank_id":bank_id,
           "source_sha256":digest,"start":utc_now(),"phases":{"train":harness.split_note(rows),"validation":harness.split_note(valid),"outer":harness.split_note(test)},
           "cold_days_interval":None,"embargo_dropped":embargo,"skipped":skipped,"outcome_sha":array_hash(np.concatenate((yv,yt))),
           "n_train_masks":np.isfinite(y).sum(0).tolist(),"completed_model_formulations":0,"errors":0,
           "records":[]}
    if args.events.exists() or args.out.exists():
        raise FileExistsError("choose a new run prefix; will not overwrite results")
    if args.names and set(args.names)-{row[0] for row in prereg["models"]}:
        raise ValueError("unknown model requested")
    chosen=[m for m in prereg["models"] if not args.names or m[0] in args.names]
    state["planned"]=len(chosen)
    atomic(args.out,state)
    args.events.parent.mkdir(parents=True,exist_ok=True)
    for m in chosen: event(args.events,state,m,"planned")
    for pos,m in enumerate(chosen,1):
        name,family,count=m
        entry={"algorithm":name,"mechanism":family,"counted_as_formulation":count}
        try:
            a=evaluator(name,x,y,xe,rows,valid,test,yv,yt,prereg)
            entry.update(a,status="scored")
            if count: state["completed_model_formulations"]+=1
            d=a["outer_frozen_policy"]
            event(args.events,state,m,"scored",priced_n=a["outer_priced"]["n_priced"],
                  matched_strict=d["fully_matched_nonempty"],prediction_sha=a["prediction_sha"],
                  score_sha=descriptor_hash(a["outer_priced"]),outcome_sha=a["outcome_sha"])
            print(f"{pos}/{len(chosen)} {name} {a['elapsed_s']:.3f}s "
                  f"shadow={a['outer_shadow_fixed_formula']['base']['counts']['signals']} "
                  f"frozen={a['frozen_policy']} cash={d['base']['free_usd']:.6f}",flush=True)
        except Exception as e:
            entry.update(status="error",error=str(e),error_type=type(e).__name__)
            state["errors"]+=1
            event(args.events,state,m,"error",error_type=type(e).__name__)
            print(f"{pos}/{len(chosen)} {name} error={type(e).__name__}: {e}",flush=True)
        state["records"].append(entry)
        state["updated"]=utc_now()
        atomic(args.out,state)
    state["end"]=utc_now()
    state["promotion"]=False
    atomic(args.out,state)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--events",type=Path,required=True)
    p.add_argument("--names",nargs="*")
    return p.parse_args(argv)


if __name__=="__main__":
    run(parse_args())
