"""Canonical selection overlap on worker banks. Never emits selection IDs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from research.marathon_rules import run as rule, extensions, cross_regime, sequential
from research.marathon_structure import run as structure, sparse
from research.sequence_retrain.run import load_records, chronological_split, confirmed_before


def digest_common(selected):
    return hashlib.sha256(json.dumps(sorted(selected),separators=(",",":")).encode()).hexdigest()


def verify(corpus,manifest,stage):
    m=json.loads(manifest.read_text())
    rows,_,sha=load_records(corpus)
    if m["corpus_sha256"]!=sha or m.get("fresh_holdout") is not False:
        raise ValueError("unexpected frozen archive")
    split=m["split_meta"]
    tr,va,te,cv,ct=chronological_split(rows,split["validation"]["from_s"],split["test"]["from_s"])
    va=[r for r in va if confirmed_before(r,ct)]
    universe=[r.id for r in te]
    common={}
    overlap=[]
    errors=[]
    check={}
    for bank in "ABCDEF":
        name="rules-F-v2.json" if bank=="F" else f"rules-{bank}.json"
        p=stage/name
        if not p.exists():
            continue
        saved={rr["experiment_id"]:rr for rr in json.loads(p.read_text())["results"]}
        if bank in "AB":
            i,z=rule.fit_matrix((tr,va,te))
            methods=rule.prediction([ma for _,ma in z],None,i,bank)
            chosen={f"marathon-rules-{bank}-{method}-{q:.3f}":tt for method,_,_,q,_,(_,tt),_ in methods}
        elif bank in "CD":
            i,z=extensions.features_ext((tr,va,te),bank)
            methods=extensions.predictions_ext([ma for _,ma in z],i,bank)
            chosen={f"marathon-rules-{bank}-{method}-{q:.3f}":tt for method,_,_,q,_,(_,tt),_ in methods}
        elif bank=="E":
            tt,vv,ee=map(cross_regime.compute,(tr,va,te))
            methods=cross_regime.prepared(tt,vv,ee)
            chosen={f"marathon-rules-E-{method}":tt for method,_,_,__,___,masks in methods if masks is not None
                    for (_,tt) in [masks]}
        else:
            ((rtr,_),(rva,_),(rte,_))=map(sequential.pack,(tr,va,te))
            chosen={}
            for j,(n,*_) in enumerate(sequential.RULES):
                a,c=(z[:,:,j] for z in (rtr,rte))
                ta,tt=(np.isfinite(z).all(1) for z in (a,c))
                if ta.sum()>=sequential.MIN_TRAIN:
                    threshold=np.quantile(a[ta],sequential.Q,axis=0)[0]
                    chosen[f"marathon-rules-F-{n}"]=(c[:,0]>threshold)&tt
        local=[]
        for exp,r in saved.items():
            mask=chosen.get(exp)
            if mask is None or rule.digest_mask(mask)!=r["prediction_sha"]:
                errors.append({"bank":bank,"id":exp,"reason":"source mask did not reproduce staged hash"})
                continue
            if len(mask)!=len(universe):
                raise ValueError("different decision universe")
            ids=[universe[p] for p in np.flatnonzero(mask)]
            key=digest_common(ids)
            common[exp]=(key,set(ids),r)
            local.append(key)
        check[name]={"matched_worker_digests":len(local),"distinct_masks":len(set(local))}
    for v in (1,2):
        name='structure.aggregates.json' if v==1 else 'structure-v2.aggregates.json'
        p=stage/name
        if not p.exists():
            continue
        doc=json.loads(p.read_text())
        extract=structure.feature_table if v==1 else sparse.local_table
        ff=list(map(extract,(tr,va,te)))
        if [r.id for r in ff[-1][0]]!=universe:
            raise ValueError("different decision universe")
        hurdles=(float(np.nanmedian(ff[0][3])),float(np.nanmedian(ff[0][2]))) if v==1 else float(np.nanmedian(ff[0][2]))
        keysof=structure.MECHANISMS if v==1 else sparse.SPEC["mechanisms"]
        choices=list(keysof)
        gate=structure.make_mask if v==1 else sparse.context
        local=[]
        for r in doc["experiments"]:
            exp=r["experiment_id"]
            if r.get("status")!="scored":
                continue
            parts=exp.split(".")
            i=choices.index(parts[2])
            x=ff[-1][1][:,i]
            mv=(gate(parts[3],ff[-1],hurdles) if v==1 else gate(ff[-1],parts[3],hurdles))&np.isfinite(x)
            ix=np.flatnonzero(mv&(x>r["score_cutoff"]))
            if structure.digest(ix.tolist())!=r["prediction_sha"]:
                errors.append({"bank":name,"id":exp,"reason":"source mask did not reproduce staged hash"})
                continue
            ids=[universe[p] for p in ix]
            key=digest_common(ids)
            common[exp]=(key,set(ids),r)
            local.append(key)
        check[name]={"matched_worker_digests":len(local),"distinct_masks":len(set(local))}
    buckets=defaultdict(list)
    for k,(sha,ids,_) in common.items():
        buckets[sha].append((k,len(ids)))
    exact_cross=[]
    for b in buckets.values():
        if b[0][1] and any(k.startswith("struct.") for k,n in b) and any(k.startswith("marathon-rules") for k,n in b):
            exact_cross.append([{"id":k,"selected":n} for k,n in b])
    def find_best(prefix):
        best=sorted(((exp,ids,r) for exp,(_,ids,r) in common.items() if exp.startswith(prefix)
                    and r.get("test",{}).get("adverse",{}).get("free_usd",0)>20),
                    key=lambda x:x[2]["test"]["adverse"]["free_usd"],reverse=True)
        return best[:5]
    for a,aid,x in find_best("marathon-rules"):
        for b,bid,y in find_best("struct."):
            if not (aid|bid):
                continue
            overlap.append({"left":a,"right":b,"left_selected":len(aid),"right_selected":len(bid),
                            "intersection":len(aid&bid),"jaccard":len(aid&bid)/len(aid|bid)})
    overlap.sort(key=lambda x:x["jaccard"],reverse=True)
    return dict(schema="meme.marathon.canonical-mask-validation.v1",source_sha=m["corpus_sha256"],archive_only=True,
                outputs=check,errors=errors,common_masks=len(common),distinct_common_masks=len(buckets),
                exact_cross_worker_nonempty_duplicate_groups=exact_cross,
                rough_winner_cross_worker_pair_max_overlap=overlap[:3])


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--corpus",type=Path,required=True)
    a.add_argument("--manifest",type=Path,required=True)
    a.add_argument("--staged-reports",type=Path,required=True)
    p=a.parse_args()
    print(json.dumps(verify(p.corpus,p.manifest,p.staged_reports),indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
