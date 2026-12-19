"""H02: on the same recorded launches, measure how attribution changes eligibility. Offline only."""
from bisect import bisect_left,bisect_right
from collections import Counter,defaultdict,deque
from datetime import datetime,timezone
from hashlib import sha256
from itertools import groupby
import argparse,csv,json,math,random
from pathlib import Path
from zipfile import ZipFile
from research.sequence_retrain import data
from research.h03_barrier import pilot as econ
from .roles import bounds
CFG=json.loads(Path(__file__).with_name("protocol.json").read_text())
BR=("raw","masked","placebo","decoded_possible","decoded_guaranteed")
def utc(t):return datetime.fromtimestamp(t,timezone.utc).isoformat()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+"\n")
def local_key(m):return sha256(m.encode()).hexdigest()
def at_clock(evidence,clock,decision_ns,row_id):
    """Only use an already verified role for the exact joined transaction and timely publication."""
    if not evidence or not clock or not isinstance(evidence,dict) or evidence.get("clock")!=clock:return None
    if type(evidence.get("publication_ns")) is not int or type(decision_ns) is not int or not 0<=evidence["publication_ns"]<decision_ns:return None
    a=evidence.get("checked_role") or {}
    if row_id is None or tuple(a.get(k) for k in ("signature","slot","mint"))!=row_id:return None
    return a["owner"] if a.get("status")=="historical_exact" and a.get("asof") is True and a.get("owner") else None

def placebo_mask(tape,mint):
    # Not an online strategy: conditional randomisation preserves each mint's number of masked buys.
    candidates=[i for i,r in enumerate(tape) if r[2] and r[1]]
    n=sum(tape[i][1]==CFG["suspect"] for i in candidates)
    seed=int.from_bytes(sha256(f"{CFG['control_seed']}:{mint}".encode()).digest(),"big")
    return set(random.Random(seed).sample(candidates,n))

def first_hits(tape,lo,hi,placebo,*,identities=None,proofs=None,decision_clocks=None):
    """Optional maps must come from the same observer. Archive has no usable exact witness keys."""
    times=[r[0] for r in tape]
    first={k:None for k in BR};evidence_at_raw=None
    for t,_ in groupby(times):
        if t<lo+15:continue
        if t+data.SPAN>=hi:break
        i,j=bisect_right(times,t-15),bisect_right(times,t)
        if j-i<8:continue
        buys=[n for n in range(i,j) if tape[n][2]]
        unique={tape[n][1] for n in buys if tape[n][1]}
        raw=len(unique);masked=len(unique-{CFG["suspect"]})
        pc=len({tape[n][1] for n in buys if n not in placebo and tape[n][1]})
        clock,cutoff=(decision_clocks or {}).get(t,(None,None))
        def known(n):
            i=(identities or {}).get(n)
            return at_clock((proofs or {}).get(i),clock,cutoff,i)
        low,high=bounds(known(n) for n in buys) if proofs and identities else ((1,len(buys)) if buys else (0,0))

        for b,v in zip(BR,[raw,masked,pc,high,low]):
            if first[b] is None and v>=3:first[b]=t
        if first["raw"]==t:evidence_at_raw=(raw,masked,pc,low,high)
    return first,evidence_at_raw

def x_at(tape,t):
    times=[r[0] for r in tape];w=tape[bisect_right(times,t-15):bisect_right(times,t)]
    # median if final evidence is a bucket of unordered messages, independent of file row ordering
    last=[r[4] for r in w if r[0]==w[-1][0]]
    from statistics import median
    return [math.log1p(t-tape[0][0]),math.log1p(median(last))],median(last)

def status_at(tape,t,hi,ordered):
    if t is None:return {"status":"no_admission","reason":"no_rule_hit","pnl":None}
    stamp=t+1
    x=econ.X
    deadline=stamp+x["entry_lag_s"]+x["entry_grace_s"]+x["hold_s"]+x["exit_lag_s"]+x["exit_grace_s"]
    if deadline>=hi:return {"status":"right_censored","reason":"incomplete_window","pnl":None}
    return econ.simulate(tape,[r[0] for r in tape],stamp,.75,"base",ordered)

def ledger(ds,obs,until=float("inf")):
    """One path for one rule. Return realized cash only on settlement, not at signal."""
    cash=1000.;lock=0.;peak=cash;losses=0;counts=Counter();pending=None;stoploss=False
    def settle(when):
        nonlocal cash,lock,losses,peak,pending,stoploss
        if pending is None:return
        buy,expiry,o=pending
        if buy is not None and when>=buy and not lock:cash-=.75;lock=.75
        if when<=expiry:return # do not recycle same-second processing across unsequenced decisions
        st=o["status"]
        if st=="priced":
            cash+=lock+o["pnl"];lock=0.;losses=(losses+1 if o["pnl"]<0 else 0);peak=max(peak,cash)
            stoploss=losses>=3 or cash<.9*peak;pending=None
        elif st=="no_entry":pending=None
        # Unknown (or right censor after request) never unlocks the account.
    for d in sorted((d for d in ds if d["t"] is not None),key=lambda d:(d["t"],d["mint_key"])):
        t=d["t"]+1
        if t>=until:break
        settle(t)
        if pending is not None:counts["busy"]+=1;continue
        if stoploss or .75>.05*cash or .75>.001*d["reserve_proxy"]*57.75:counts["risk_refusal"]+=1;continue
        o=obs[d["decision_id"]];s=o["status"]
        if s=="right_censored":counts["right_censored"]+=1;continue
        counts["attempts"]+=1;counts[s]+=1
        pending=(o.get("entry"),o.get("exit") if s=="priced" else (t+2 if s=="no_entry" else float("inf")),o)
    settle(math.nextafter(until,-math.inf) if math.isfinite(until) else until);return dict(free_usd=round(cash,8),locked_usd=lock,priced_pnl_usd=round(cash+lock-1000,8),counts=dict(counts))

def trained(fixed):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train=fixed["july"];output={}
    if not train or len({v["y"] for v in train})<2:
        return {"status":"insufficient_two_class_training"}
    for split in ("earlier","pump"):
        test=fixed[split];out={}
        if not test:output[split]={"status":"no_priced_test"};continue
        for feat,cols in (("stage_depth",(0,1)),("plus_raw",(0,1,2)),("plus_masked_proxy",(0,1,3)),("plus_placebo_proxy",(0,1,4))):
            X=lambda rows:np.array([[v["x"][c] for c in cols] for v in rows])
            model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500,random_state=0))
            model.fit(X(train),[v["y"] for v in train])
            p=np.clip(model.predict_proba(X(test))[:,1],1e-12,1-1e-12)
            y=np.array([v["y"] for v in test])
            losses=-np.log(np.where(y,p,1-p))
            out[feat]={"log_loss_nats":round(float(losses.mean()),8),"brier":round(float(((p-y)**2).mean()),8)}
        out.update(n_priced=len(test),n_training_priced=len(train),decoded=None,graph=None,
                   missing_reason="No same-clock role or inter-mint link proof at the historical decision.")
        output[split]=out
    return output

def run(archive,out):
    import pyarrow as pa,pyarrow.parquet as pq
    archive,out=Path(archive),Path(out)
    if data.sha(archive)!=CFG["archive_sha256"]:raise ValueError("archive SHA mismatch")
    out.mkdir(exist_ok=False,parents=True)
    ds,os=[],[];fo=defaultdict(list);summary={};seen=set();daily=[]
    with ZipFile(archive) as z:
        for split in CFG["archive_splits"]:
            _,tapes,counts=data.read_member(z,split)
            lo=min(t[0][0] for t in tapes.values());hi=max(t[-1][0] for t in tapes.values())+1
            by=defaultdict(list);cmp=Counter();matched=defaultdict(list);reasons=Counter()
            for mint,tape in tapes.items():
                if mint in seen:continue
                key=local_key(mint);pm=placebo_mask(tape,mint);hits,rawcounts=first_hits(tape,lo,hi,pm)
                raw_t=hits["raw"]; mask_t=hits["masked"];pc_t=hits["placebo"]
                for other,t in (("masked",mask_t),("placebo",pc_t)):
                    if raw_t==t:cl="both_none" if raw_t is None else "same_time"
                    elif t is None:cl="lost"
                    elif raw_t is None:cl="gained"
                    else:cl="later" if t>raw_t else "earlier"
                    cmp[other+"_"+cl]+=1
                if raw_t is not None and rawcounts[3]<3<=rawcounts[4]:cmp["ambiguous_at_raw"]+=1
                cache={};base={}
                for b in BR:
                    t=hits[b];did=key+":"+split+":"+b
                    if t not in cache:
                        cache[t]=status_at(tape,t,hi,split=="pump")
                        base[t]=x_at(tape,t) if t is not None else ([],None)
                    o=cache[t];v,depth=base[t]
                    d={"decision_id":did,"mint_key":key,"cohort":split,"branch":b,"t":t,
                       "reserve_proxy":depth,"decision_reason":"no_admission" if t is None else ("unverified_upper_bound_not_a_signal" if b=="decoded_possible" else "archive_proxy"),
                       "raw_lower_roles":None if rawcounts is None else rawcounts[3],"raw_upper_roles":None if rawcounts is None else rawcounts[4]}
                    ds.append(d); by[b].append(d)
                    # Only status/cash aggregates for lot; internal per-trade output stays local.
                    os.append(dict(decision_id=did,status=o["status"],reason=o.get("reason"),entry=o.get("entry"),exit=o.get("exit"),pnl=o.get("pnl")))
                    if b=="raw" and o["status"]=="priced":
                        fo[split].append(dict(y=int(o["pnl"]>0),x=v+[math.log1p(rawcounts[k]) for k in (0,1,2)]))
                if raw_t is not None:
                    for mask,t in (("masked",mask_t),("placebo",pc_t)):
                        if t is not None and t!=raw_t and cache[raw_t]["status"]=="priced" and cache[t]["status"]=="priced":
                            matched[mask].append((t-raw_t,cache[raw_t]["pnl"],cache[t]["pnl"]))
            obs={o["decision_id"]:o for o in os if o["decision_id"].split(":")[-2]==split}
            branches={}
            for b,dd in by.items():
                c=Counter(obs[d["decision_id"]]["status"] for d in dd)
                report=dict(all_first_seen=len(dd),admitted=sum(d["t"] is not None for d in dd),outcomes=dict(c))
                nb=[obs[d["decision_id"]]["pnl"] for d in dd if obs[d["decision_id"]]["status"]=="priced"]
                report["mean_priced_net_usd"]=round(sum(nb)/len(nb),8) if nb else None
                if b=="decoded_possible":report["account"]=None # upper bound is not a realizable policy
                else:report["account"]=ledger(dd,obs)
                branches[b]=report
                if report["account"] is not None:
                    all_days=sorted({utc(d["t"])[:10] for d in dd if d["t"] is not None}
                                    | {utc(lo)[:10],utc(hi-1)[:10]})
                    # Record daily *increments* on one continuous account; no daily reset.
                    previous=1000.
                    for day in all_days:
                        upto=[d for d in dd if d["t"] is not None and utc(d["t"])[:10]<=day]
                        midnight=int(datetime.fromisoformat(day+"T00:00:00+00:00").timestamp())+86400
                        snapshot=ledger(upto,obs,midnight)
                        daily.append(dict(cohort=split,day=day,branch=b,free_usd=snapshot["free_usd"],
                                          capital_delta_free_usd=round(snapshot["free_usd"]-previous,8),locked_usd=snapshot["locked_usd"]))
                        previous=snapshot["free_usd"]
            pair={k:{"n":len(xs),"mean_extra_s":sum(x[0] for x in xs)/len(xs),"mean_raw_usd":sum(x[1] for x in xs)/len(xs),"mean_alternative_usd":sum(x[2] for x in xs)/len(xs)} for k,xs in matched.items() if xs}
            summary[split]=dict(clock="archived event second; not bot publication",window=[utc(lo),utc(hi)],
                raw_counts=counts,total_recorded_mints=len(tapes),previously_seen=len(seen&tapes.keys()),
                branch=branches,comparison=cmp,retimed_both_priced=pair)
            seen.update(tapes)
    for name,rows in (("decisions",ds),("outcomes",os)):
        pq.write_table(pa.Table.from_pylist(rows),out/(name+".parquet"),compression="zstd")
    with (out/"daily.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(daily[0]));w.writeheader();w.writerows(daily)
    report=dict(summary=summary,models=trained(fo),strict_archive_role_witnesses=0)
    dump(out/"aggregate.json",report)
    digest=lambda p:sha256(Path(p).read_bytes()).hexdigest()
    files=["decisions.parquet","outcomes.parquet","daily.csv","aggregate.json"]
    dump(out/"manifest.json",dict(protocol=CFG,protocol_sha256=digest(Path(__file__).with_name("protocol.json")),
        code_sha256={k:digest(Path(__file__).with_name(k)) for k in ("pilot.py","roles.py")},
        outputs_sha256={k:digest(out/k) for k in files},cohort_windows={k:s["window"] for k,s in summary.items()},
        note="All October data already used for development; no independent trading effect or actual receipt time."))
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--archive",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();print(json.dumps(run(a.archive,a.out),indent=2,sort_keys=True))
