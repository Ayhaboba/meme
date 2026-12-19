"""Sparse tape hypotheses with fault-tolerant observational cohorts."""
from bisect import bisect_left
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math

import numpy as np

from research.marathon_structure import run as tools
from research.sequence_retrain import run as harness

SPEC_PATH=Path(__file__).with_name("sparse_protocol.json")
SPEC=json.loads(SPEC_PATH.read_text())


def end_run(state):
    acc=0
    for bit in reversed(state):
        if not bit:
            break
        acc+=1
    return acc


def local_table(rows):
    x=np.full((len(rows),32),np.nan)
    depth=np.full(len(rows),np.nan)
    age=np.full(len(rows),np.nan)
    mass=np.full(len(rows),np.nan)
    gap=np.full(len(rows),np.nan)
    breadth=np.full(len(rows),np.nan)
    current_volume=np.full(len(rows),np.nan)
    last_count=np.full(len(rows),np.nan)
    for i,r in enumerate(rows):
        a=np.asarray(r.steps,dtype=float)
        t=np.asarray(r.step_times)
        o=(a[:,6] > .5) & (t < r.decision_time)
        if not o.any():
            continue
        occ=a[o]
        tm=t[o]
        v=np.expm1(occ[:,1])
        count=np.expm1(occ[:,0])
        b=np.expm1(occ[:,3])
        d=np.expm1(occ[:,5])
        p=occ[:,4]
        press=2*occ[:,2]-1
        pressure=v*press
        lag=r.decision_time-tm
        w=np.exp2(-lag/3)
        age[i]=float(r.decision_time-tm[0])
        breadth[i]=b[-1]
        mass[i]=pressure[-1]/max(.01,d[-1])
        current_volume[i]=v[-1]/max(.01,d[-1])
        depth[i]=d[-1]
        gap[i]=float(lag[-1])
        last_count[i]=round(count[-1])
        historical=len(occ)>1
        td=np.diff(tm)
        dp=np.diff(p)
        vert=.0125*2+.0025*2+2*.00013*57.75/.75
        zz=np.nan
        vals=[
            count[-1]-count[:-1].mean() if historical else zz,
            v[:-1].mean()-v[-1] if historical else zz,
            float(np.dot(count,w)/np.sum(w)),
            count[-1]/max(.01,v[-1]),
            v[-1]/max(1.,count[-1]),
            b[-1]/max(1.,count[-1]),
            b[-1]-b[:-1].max() if historical else zz,
            mass[i],
            p[-1]-pressure.sum()/max(.01,d[-1]),
            p[-1]-np.median(p[:-1]) if historical else zz,
            d.min(),
            v[-1]/max(.01,d.min()),
            d[-1]/max(.01,float(v.sum())),
            (d[-1]-d[0])/max(.01,d[0]) if historical else zz,
            td[-1] if historical else zz,
            end_run(o[t < r.decision_time]),
            -np.std(td) if len(td)>1 else zz,
            np.median(td)-lag[-1] if historical else zz,
            dp[-1]*(press[-1]-press[-2]) if historical else zz,
            mass[i]-dp[-1] if historical else zz,
            zz,zz,zz,zz,zz,zz,
            (d[-1]-d[0])/max(.01,v.sum()) if historical else zz,
            float(b.sum()/max(1,count.sum())) if historical and d[-1]>d[0] else zz,
            float(np.abs(dp).sum()/vert) if historical else zz,
            end_run((2*a[:,2]-1>0)[t<r.decision_time] & o[t<r.decision_time]),
            -mass[i] if historical and dp[-1]>=0 and mass[i]<0 else zz,
            -float(np.maximum(-pressure,0.).sum()/max(.01,d.min())),
        ]
        x[i]=vals
    ts=[r.decision_time for r in rows]
    for i,t in enumerate(ts):
        if not math.isfinite(depth[i]):
            continue
        hi=bisect_left(ts,t,hi=i)
        lo=bisect_left(ts,t-120,hi=hi)
        x[i,20]=-(hi-lo)
        low=bisect_left(ts,t-1800,hi=hi)
        ix=(np.flatnonzero(np.isfinite(depth[low:hi]))+low)[-10:]
        if len(ix)<5:
            continue
        x[i,21]=float(np.mean(mass[ix]))
        x[i,22]=depth[i]-np.median(depth[ix])
        x[i,23]=np.median(age[ix])-age[i]
        x[i,24]=breadth[i]-np.median(breadth[ix])
        x[i,25]=current_volume[i]-np.median(current_volume[ix])
    matching=[replace(r,depth_sol=float(d) if math.isfinite(d) else None)
              for r,d in zip(rows,depth,strict=True)]
    return matching,x,depth,age,last_count,gap


def context(table,name,train_median):
    _,_,d,a,n,_=table
    defined=np.isfinite(d)
    if name=="open":
        return defined
    if name=="early":
        return defined & (a<=6)
    if name=="thin":
        return defined & (d<train_median)
    if name=="last_batch":
        return defined & (n>=3)
    raise ValueError(name)


def execute(corpus, output, ledger):
    rows,rejects,source_sha=harness.load_records(corpus)
    if source_sha!=SPEC["source_sha"]:
        raise ValueError("unapproved corpus hash")
    flags=tools.read_flags(corpus)
    tr,va,te=tools.cohorts(rows)
    ts,vs,es=map(local_table,(tr,va,te))
    m=float(np.nanmedian(ts[2]))
    if not math.isfinite(m):
        raise ValueError("no preregistered eligible training depths")
    out={"source_sha":source_sha,"protocol_sha":sha256(SPEC_PATH.read_bytes()).hexdigest(),"reused_october":True,
         "cutoffs":[tools.PROTOCOL["train_cutoff"],tools.PROTOCOL["validation_cutoff"]],
         "train_rows":len(tr),"validation_rows":len(va),"test_rows":len(te),"rejects":rejects,
         "trained_context_median_depth":m,
         "no_observed_predecision_bins":{k:int(np.sum(~np.isfinite(t[2]))) for k,t in (("train",ts),("validation",vs),("test",es))},
         "planned":len(SPEC["mechanisms"])*len(SPEC["context_definition"]),"experiments":[]}
    with open(ledger,"w") as log:
        for i,k in enumerate(SPEC["mechanisms"]):
            for j,name in enumerate(SPEC["context_definition"]):
                e={"experiment_id":f"struct.v2.{k}.{name}","mechanism_id":f"struct.v2.{k}",
                   "timestamp":datetime.now(timezone.utc).isoformat(),"author":"structure",
                   "family":"sparse-tape-structure","kind":"hypothesis" if j==0 else "parameter_variant",
                   "source_sha":source_sha,"price_proof":"archive_proxy_only"}
                vals=ts[1][:,i]
                tr_mask=context(ts,name,m) & np.isfinite(vals)
                count=int(tr_mask.sum())
                e["train_support"]=count
                if count < SPEC["min_support"]:
                    e.update(status="error",reason="too_few_train_eligible_scores",priced_n=0,matched_strict=False)
                else:
                    cutoff=float(np.quantile(vals[tr_mask],SPEC["quantile"]))
                    e["score_cutoff"]=cutoff
                    for cname,table in (("validation",vs),("test",es)):
                        matching,x,*_=table
                        mv=context(table,name,m) & np.isfinite(x[:,i])
                        ix=np.flatnonzero(mv & (x[:,i]>cutoff))
                        seed=SPEC["seed"]+10*i+j+(1000 if cname=="test" else 0)
                        e[cname]=tools.evaluate(matching,{matching[z].id for z in ix},mv,flags,seed,SPEC["paths"])
                        if cname=="test":
                            e["prediction_sha"]=tools.digest(ix.tolist())
                    e.update(status="scored",priced_n=e["test"]["base"]["counts"]["priced_exits"],
                             matched_strict=e["test"]["matched_strict"])
                    e["outcome_sha"]=tools.digest(e["test"])
                    e["score_sha"]=tools.digest({"key":k,"context":name,"cutoff":cutoff,"prediction_sha":e["prediction_sha"]})
                out["experiments"].append(e)
                lean={key:value for key,value in e.items() if key not in {"validation","test"}}
                log.write(json.dumps(lean,sort_keys=True,allow_nan=False)+"\n")
                log.flush()
                if len(out["experiments"])%10==0 or len(out["experiments"])==out["planned"]:
                    tools.write_json(output,out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("--out",required=True)
    p.add_argument("--ledger",required=True)
    a=p.parse_args()
    print({k:v for k,v in execute(a.corpus,a.out,a.ledger).items() if k!="experiments"})
