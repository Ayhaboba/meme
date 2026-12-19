"""Local scorer, not an RPC verifier. Source must retain an independently checked complete buy-prefix for every opportunity."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from .pilot import at_clock

def features(p):
    """Build four nested vectors at the same decision. Do not repair missing observations later."""
    clock=p["clock_id"]; t=p["decision_ns"]
    if not clock or not isinstance(t,int) or not p.get("complete_prefix"):return None,"incomplete_prefix"
    if not isinstance(p.get("prefix_published_ns"),int) or not 0<=p["prefix_published_ns"]<t:return None,"late_prefix"
    age,depth=p["age_s"],p["reserve"];buys=p["buys"]
    if not all(isinstance(v,(float,int)) and math.isfinite(v) for v in (age,depth)) or age<0 or depth<=0:return None,"bad_depth_or_age"
    ids=set();raw=set();eids=set()
    for b in buys:
        k=tuple(b["identity"]) # sig, slot, mint
        if len(k)!=3 or k in eids:return None,"ambiguous_operation"
        eids.add(k)
        if b.get("raw_id"):raw.add(b["raw_id"])
        owner=at_clock(b.get("proof"),clock,t,k)
        if owner is None:return None,"unresolved_role"
        ids.add(owner)
    if not p.get("complete_prior_graph"):return None,"missing_prior_graph"
    if p.get("graph_clock")!=clock or not isinstance(p.get("graph_published_ns"),int) or not 0<=p["graph_published_ns"]<t:return None,"late_prior_graph"
    # Degree-normalized density of independently proven earlier cross-mint co-participation.
    # No PID, no economic identity; same-mint edges cannot supply the evidence.
    edges=set()
    for e in p["edges"]:
        if e["clock"]!=clock or not 0<=e["published_ns"]<t:continue
        if not e.get("proven") or not e.get("other_mint") or e["other_mint"]==p["mint_group"]:continue
        a,b=e["u"],e["v"]
        if a!=b and a in ids and b in ids:edges.add(tuple(sorted((a,b))))
    n=len(ids);return [math.log1p(age),math.log1p(depth),math.log1p(len(raw)),math.log1p(n),
                         len(edges)/(n*(n-1)/2) if n>=2 else 0.],"ok"

def score(rows):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    reason=Counter();support={"fit":[],"test":[]};earliest=None;seen=set();test_mints=set()
    for p in rows:
        cohort=p["cohort"]
        if cohort not in support:raise ValueError("unrecognized cohort")
        mint=p["mint_group"]
        if (cohort,mint) in seen:raise ValueError("expected one preselected opportunity per mint per cohort")
        seen.add((cohort,mint))
        if cohort=="test":
            test_mints.add(mint)
            earliest=p["decision_utc_ns"] if earliest is None else min(earliest,p["decision_utc_ns"])
        f,why=features(p);reason[cohort+":"+why]+=1
        if p.get("outcome")!="priced":reason[cohort+":"+p.get("outcome","unknown")]+=1;continue
        if f is None:continue
        if not isinstance(p.get("label_utc_ns"),int) or not p["decision_utc_ns"]<p["label_utc_ns"]:reason[cohort+":label_clock_unknown"]+=1;continue
        pnl=p["net_usd"]
        if isinstance(pnl,bool) or not isinstance(pnl,(int,float)) or not math.isfinite(pnl):raise ValueError("invalid priced label")
        support[cohort].append((mint,p["label_utc_ns"],f,int(pnl>0)))
    fit=[r for r in support["fit"] if r[0] not in test_mints and earliest is not None and r[1]<earliest]
    te=support["test"];out=dict(reasons=dict(reason),fit=len(fit),test=len(te),purged_fit=len(support["fit"])-len(fit))
    if not len(te) or len({r[3] for r in fit})<2:return dict(out,status="INSUFFICIENT_COMMON_SUPPORT")
    scores={}
    for name,n in (("stage_depth",2),("plus_raw",3),("plus_decoded",4),("plus_prior_links",5)):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=0))
        m.fit([r[2][:n] for r in fit],[r[3] for r in fit])
        pr=np.clip(m.predict_proba([r[2][:n] for r in te])[:,1],1e-12,1-1e-12);y=np.array([r[3] for r in te])
        scores[name]=dict(log_loss_nats=float(-np.log(np.where(y,pr,1-pr)).mean()),brier=float(((pr-y)**2).mean()))
    return dict(out,status="DESCRIPTIVE_PRICED_COMMON_SUPPORT_ONLY",scores=scores)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--research-panel",required=True);a=p.parse_args()
    with Path(a.research_panel).open() as f:print(json.dumps(score(json.loads(s) for s in f if s.strip()),indent=2,sort_keys=True))
