"""Replay the frozen H03 archive diagnostic. No wallet, RPC, live weights or new holdout."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from itertools import groupby
from math import log, log1p
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research.sequence_retrain import data
from .barrier import continuous_x

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "protocol.json").read_text())
X = CFG["execution"]
P = CFG["portfolio"]
BLOCK = "ARCHIVE_ONLY_NO_SOL_STATE_CAPACITY_OR_PROOF_CLOCKS"
SCENARIOS = ("base", "stress", "extra", "independent")
SPLITS = ("july", "earlier", "pump")


def position(x, y, lot):
    d = (lot / X["sol_usd"] - X["network_fee_sol"]) / (1 + X["venue_fee"])
    # Haircut on received inventory, not extra deduction on virtual quote.
    curve_tokens = y*d/(x+d)
    return d, curve_tokens*(1-X["slippage_each_side"])


def sale(x, k, a):
    return x*a/(k/x+a)


def target(lot, scenario):
    principal = lot / X["sol_usd"] * (1 + (X["stress_roundtrip_lot_frac"] if scenario == "stress" else 0))
    return (principal + X["network_fee_sol"]) / ((1-X["venue_fee"])*(1-X["slippage_each_side"]))


@dataclass
class Candidate:
    stamp: int
    mint: str
    split: str
    depth: float
    count: int
    age: int
    x: list
    o: dict


def features(history, stamp, lot, scenario, age):
    """Treat trailing complete archive seconds as a *proxy* for a published prefix."""
    s = history[-1]
    x, y = s[4], s[4]/s[5]
    k = x*y
    hs = tuple(r[0] for r in history)
    d,a = position(x,y,lot)
    gaps = []
    # Recent completed changes over 1/2/3-second intervals proxy the drift
    # at not-yet-known purchase. Do not query the actual future fill here.
    for lag in X["prefix_scenarios_s"]:
        j = bisect_right(hs, stamp-1-lag)-1
        drift = x-history[j][4] if j >= 0 else 0.
        projected_x = max(x/2, x+drift)
        dd,aa = position(projected_x,k/projected_x,lot)
        gaps.append((continuous_x(aa,k,target(lot,scenario))-(projected_x+dd))/projected_x)
    signed = sum(r[3]*(1 if r[2] else -1) for r in history)
    volume = sum(r[3] for r in history)
    old = history[0]
    basic = [log1p(age), log1p(x)]
    common = basic + [log1p(len(history)), log1p(volume), signed/max(volume,1e-12),
                      log(s[5]/old[5]), (x-old[4])/x, stamp-s[0], log1p(sum(r[2] for r in history))]
    # Gap and the hypothetical quote requirement, never a proof of real capacity.
    return x, common + gaps + [target(lot,scenario)/x, d/x, a/y]


def ordered_keys(rows):
    keys=[tuple(r[6:]) for r in rows]
    return keys==sorted(set(keys))


def select(tape, times, start, end, extra_slots, ordered):
    i = bisect_left(times,start)
    if i == len(times) or times[i] > end:
        return None, "no_event_in_window"
    if ordered and not ordered_keys(tape[i:bisect_right(times,end)]):
        return None, "chain_and_time_order_disagree_or_duplicate"
    if extra_slots:
        if ordered:
            base = tape[i][6]
            while i < len(tape) and times[i] <= end and tape[i][6] <= base:
                i += 1
        else:
            i = bisect_left(times,start+1)
        if i == len(times) or times[i] > end:
            return None, "no_event_after_delay"
    if not ordered and bisect_right(times,times[i])-bisect_left(times,times[i]) > 1:
        return None, "same_second_order_unproved"
    return i, None


def simulate(tape, times, stamp, lot, scenario, ordered):
    start = stamp + X["entry_lag_s"]
    end = start + X["entry_grace_s"]
    i,reason = select(tape,times,start,end,scenario=="extra",ordered)
    empty = dict(status="no_entry", reason=reason, entry=None, exit=None, locked=0.,
                 pnl=None, barrier=None, sign=None, fill=None, required_delta=None)
    if i is None:
        return empty
    b = tape[i]
    buy_x,buy_y = b[4],b[4]/b[5]
    d,a = position(buy_x,buy_y,lot)
    start_sell = times[i]+X["hold_s"]+X["exit_lag_s"]
    stop_sell = start_sell+X["exit_grace_s"]
    j,reason = select(tape,times,start_sell,stop_sell,scenario=="extra",ordered)
    home_k = buy_x*buy_y
    required = target(lot,scenario)
    gap0 = continuous_x(a,home_k,required)-(buy_x+d)
    partial = dict(empty,status="unknown_exit", reason=reason, entry=times[i],
                   locked=lot,fill=a,required_delta=gap0)
    if j is None:
        return partial
    if ordered and not ordered_keys(tape[i:j+1]):
        return dict(partial,reason="chain_and_time_order_disagree_or_duplicate")
    def state(z):
        r=tape[z]
        k=r[4]**2/r[5]
        return r[4]+(0. if scenario=="independent" else d), k
    final_x,final_k=state(j)
    g=sale(final_x,final_k,a)
    proceeds = max(0.,X["sol_usd"]*(g*(1-X["venue_fee"])*(1-X["slippage_each_side"])-X["network_fee_sol"]))
    pnl = proceeds - lot - (lot*X["stress_roundtrip_lot_frac"] if scenario=="stress" else 0)
    # First observed barrier passage in the diagnostic path. This is a label,
    # never the chosen exit. Exclude ambiguous earlier seconds in unordered data.
    barrier=False
    for z in range(i+1,j+1):
        if not ordered and bisect_right(times,times[z])-bisect_left(times,times[z]) > 1:
            continue
        r,k=state(z)
        if sale(r,k,a)>=required:
            barrier=True
            break
    return dict(partial,status="priced",reason="archive_proxy_no_real_capacity_or_proof",
                exit=times[j],pnl=pnl,barrier=int(barrier),sign=int(tape[j][5]>b[5]),locked=0.)


def extract(archive):
    if data.sha(archive)!=CFG["source_sha256"]:
        raise ValueError("archive SHA mismatch")
    groups, raw, seen, prior_end = {}, {}, set(), None
    with ZipFile(archive) as z:
        for split in SPLITS:
            _, tapes, counts=data.read_member(z,split)
            lo=min(t[0][0] for t in tapes.values())
            hi=max(t[-1][0] for t in tapes.values())+1
            if prior_end is not None and prior_end>lo:
                raise ValueError("overlapping source cohort windows")
            raw[split]=dict(counts,window=[lo,hi],repeated_mints=len(seen&tapes.keys()))
            prior_end=hi
            points=[]
            drops=Counter()
            for mint,tape in tapes.items():
                if mint in seen:
                    continue
                sig=data.first_signal(tape,lo,hi-30)
                if not sig:
                    drops["no_signal_in_purged_window"]+=1
                    continue
                # Signal computed from a *fully closed* second. stamp is the
                # next boundary. This produces the legacy +2s offset from the signal label.
                stamp=sig[0]+1
                times=tuple(r[0] for r in tape)
                a,b=bisect_left(times,stamp-15),bisect_left(times,stamp)
                if split=="pump":
                    if not ordered_keys(tape[a:b]):
                        # Future malformed order can invalidate labels, never past eligibility.
                        drops["chain_and_time_order_disagree_or_duplicate"]+=1
                        continue
                # Never use file ordering for an unknown same-second last mark.
                # Ambiguous entire seconds are unavailable to price features.
                hist=tape[a:b] if split=="pump" else [
                    block[0] for _,g in groupby(tape[a:b],lambda r:r[0]) if len(block:=list(g))==1
                ]
                if not hist:
                    drops["no_unambiguous_predecision_state"]+=1
                    continue
                points.append((mint,stamp,tape,times,hist,stamp-times[0]))
            seen.update(tapes)
            groups[split]=points
            raw[split]["drop_reasons"]=dict(drops)
    return groups,raw


def model_rows(groups, lot, scenario):
    out={}
    for split,points in groups.items():
        L=[]
        for mint,stamp,tape,times,hist,age in points:
            depth,x=features(hist,stamp,lot,scenario,age)
            o=simulate(tape,times,stamp,lot,scenario,split=="pump")
            L.append(Candidate(stamp,mint,split,depth,len(hist),age,x,o))
        out[split]=sorted(L,key=lambda r:(r.stamp,sha256(r.mint.encode()).digest()))
    return out


def logistic(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not len(y):
        raise ValueError("no training labels")
    if len(set(y))==1:
        return lambda z: np.full(len(z),(sum(y)+.5)/(len(y)+1))
    m=make_pipeline(StandardScaler(), LogisticRegression(C=.1,max_iter=400))
    m.fit(x,y)
    return lambda z:m.predict_proba(z)[:,1]


def ridge(x,y):
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if not len(y):
        raise ValueError("no training labels")
    m=make_pipeline(StandardScaler(),Ridge(alpha=10))
    m.fit(x,y)
    return m.predict


def predictions(train,evaluate,lot):
    prices=[r for r in train if r.o["status"]=="priced"]
    X0=[r.x for r in train]
    X1=[r.x for r in evaluate]
    Z0=[r.x for r in prices]
    known=[r for r in train if r.o["status"]!="no_entry"]
    entry=logistic(X0,[int(r.o["status"]!="no_entry") for r in train])(X1)
    observed=logistic([r.x for r in known],[int(r.o["status"]=="priced") for r in known])(X1)
    # On a common priced subset compare predicted probability of positive
    # net and mean USD. Control labels barrier/sign are distinct; report their
    # own probability scores separately, not as if the labels were equal.
    y=[r.o["pnl"] for r in prices]
    positive=[int(u>0) for u in y]
    directp=logistic(Z0,positive)(X1)
    direct=ridge(Z0,y)(X1)
    output={"direct_ev":(entry*(observed*direct-(1-observed)*lot),direct,directp,None,None)}
    for method,key,n in [("barrier_logit","barrier",14),("price_sign_logit","sign",14),
                         ("depth_age","sign",2),("barrier_no_gap","barrier",9)]:
        label=[r.o[key] for r in prices]
        p=logistic([s[:n] for s in Z0],label)([s[:n] for s in X1])
        def cond(z,val):
            subset=[a for a,b in zip(z,label) if b==val]
            return (sum(subset)+5*np.mean(z))/(len(subset)+5)
        u=p*cond(y,1)+(1-p)*cond(y,0)
        pp=p*cond(positive,1)+(1-p)*cond(positive,0)
        output[method]=(entry*(observed*u-(1-observed)*lot),u,pp,p,key)
    return output


def metrics(rows,pred):
    priced=np.array([r.o["status"]=="priced" for r in rows])
    pnl=np.array([r.o["pnl"] if r.o["pnl"] is not None else np.nan for r in rows])[priced]
    result={}
    for name,(ev,usd,prob,event,key) in pred.items():
        result[name]=dict(n_priced=len(pnl),max_expected_usd=float(np.max(ev)),mse_priced=float(np.mean((pnl-usd[priced])**2)),
                          brier_net_positive=float(np.mean(((pnl>0)-prob[priced])**2)),
                          select_positive_ev=int(np.sum(ev>0)))
        if event is not None:
            labels=np.array([r.o[key] for r in rows if r.o["status"]=="priced"])
            result[name]["brier_own_target"]=float(np.mean((labels-event[priced])**2))
    return result


def stratum(r):
    return (int(r.count>=12),int(r.depth>=35))


def rate(rows, selection):
    groups=Counter(map(stratum,rows))
    positive=Counter(stratum(r) for r,s in zip(rows,selection) if s)
    return {k:positive[k]/v for k,v in groups.items()}


def ledger(rows, decisions, lot, omit=frozenset()):
    cash=P["capital_usd"]; lost=0.; locked=0.; free_at=-1
    streak=0; peak=cash; dd=0.; status=Counter(); day=Counter(); closes=[]; selections=[]
    for i, (r,take) in enumerate(zip(rows,decisions)):
        if not take:
            continue
        status["signals"]+=1
        if locked or r.stamp<free_at:
            status["occupied"]+=1
            continue
        if (streak>=P["consecutive_loss_stop"] or cash<lot or cash-lot<P["capital_usd"]*(1-P["max_start_drawdown"])
                or lot>cash*P["cash_fraction"] or lot>r.depth*X["sol_usd"]*P["depth_fraction"]):
            status["risk_declined_proxy_virtual_depth"]+=1
            continue
        o=r.o
        selections.append(i)
        status["attempts"]+=1
        status[o["status"]]+=1
        d=datetime.fromtimestamp(r.stamp,timezone.utc).date().isoformat()
        if o["status"]=="no_entry":
            free_at=r.stamp+X["entry_lag_s"]+X["entry_grace_s"]+1
            day[d]+=0.
        elif o["status"]=="unknown_exit":
            locked=lot;cash-=lot;day[d]-=lot
        else:
            free_at=o["exit"]+1
            p=o["pnl"] if i not in omit else min(0.,o["pnl"])
            loss=p<0
            streak=streak+1 if loss else 0
            cash+=p;lost+=p;day[d]+=p
            closes.append((p,i))
        peak=max(peak,cash);dd=max(dd,1-cash/peak)
    return dict(cash=cash,locked=locked,realized=lost,stress_dd=dd,counts=dict(status),
                daily=dict(day),closes=closes,selections=selections)


def assess(rows, lot, scenario, decision_out, outcome_out, daily):
    tr,va,te=[rows[s] for s in SPLITS]
    valid=predictions(tr,va,lot)
    pred=predictions(tr,te,lot)
    result={k:dict(Counter(r.o["status"] for r in rr)) for k,rr in rows.items()}
    result["paired_scores"]=metrics(te,pred)
    priced=[r.o for r in te if r.o["status"]=="priced"]
    values=np.array([o["pnl"] for o in priced])
    result["priced_shadow_diagnostic"]=dict(
        mean_usd=float(values.mean()), mean_usd_without_top5=float(np.sort(values)[:-5].mean()),
        positives=int((values>0).sum()), observed_crosses=sum(o["barrier"] for o in priced),
        chart_rose=sum(o["sign"] for o in priced),
        inflow_sol_p10_p50_p90=np.quantile([o["required_delta"] for o in priced],[.1,.5,.9]).tolist(),
        virtual_depth_guard_pass=sum(r.depth*X["sol_usd"]*P["depth_fraction"]>=lot for r in te),
        max_virtual_depth_sol=max(r.depth for r in te))
    closed={}
    assessment_days={datetime.fromtimestamp(r.stamp,timezone.utc).date().isoformat() for r in te}
    for name,(ev,_,_,_,_) in pred.items():
        mask=ev>0
        record=ledger(te,mask,lot)
        best=[i for p,i in sorted(record["closes"],reverse=True)[:5] if p>0]
        record["cash_win_capped_top5"]=ledger(te,mask,lot,frozenset(best))["cash"]
        # Random attempts rates estimated solely in earlier development cohort.
        rates=rate(va,valid[name][0]>0)
        rng=np.random.default_rng(746)
        rate_vec=np.array([rates.get(stratum(r),0.) for r in te])
        rc=[];ra=[];rlocked=[]; rd=Counter()
        for _ in range(P["seeds"]):
            rr=ledger(te,rng.random(len(te))<rate_vec,lot)
            rc.append(rr["cash"]);ra.append(rr["counts"].get("attempts",0));rlocked.append(rr["locked"]>0)
            for day,v in rr["daily"].items():
                rd[day]+=v/P["seeds"]
        record["random_cash_p05_p50_p95"]=[float(x) for x in np.quantile(rc,[.05,.5,.95])]
        record["random_cash_mean"]=float(np.mean(rc))
        record["random_attempts_mean"]=float(np.mean(ra))
        record["random_locked_fraction"]=float(np.mean(rlocked))
        record["random_rate_validation"]={str(k):v for k,v in rates.items()}
        for dy in sorted(assessment_days):
            strategy=record["daily"].get(dy,0.)
            daily.append(dict(lot=lot,scenario=scenario,method=name,utc=dy,policy_cash_delta=strategy,
                              random_mean_cash_delta=rd[dy],paired_cash_delta=strategy-rd[dy],wait_cash_delta=0.))
        # Neither raw identifiers nor selected rows go into public aggregate.
        del record["selections"],record["closes"]
        closed[name]=record
    result["archive_proxy_accounts"]=closed
    result["wait_account"]=P["capital_usd"]
    result["causally_admitted"]=0
    for split, rr in rows.items():
        result["reasons_"+split]=dict(Counter(r.o["reason"] for r in rr))
        for j,r in enumerate(rr):
            rid=sha256(f"{split}:{r.stamp}:{r.mint}".encode()).hexdigest()
            row=dict(id=rid,lot=lot,scenario=scenario,split=r.split,stamp_event_proxy=r.stamp)
            dec=dict(row,gate=BLOCK,virtual_depth=r.depth,observation_count=r.count,age=r.age,
                     predicted_ev_barrier=float(pred["barrier_logit"][0][j]) if split=="pump" else None,
                     predicted_ev_sign=float(pred["price_sign_logit"][0][j]) if split=="pump" else None,
                     predicted_ev_direct=float(pred["direct_ev"][0][j]) if split=="pump" else None)
            decision_out.append(dec)
            outcome_out.append(dict(row,**r.o))
    return result


def run(archive,out):
    import pyarrow as pa
    import pyarrow.parquet as pq
    out.mkdir(exist_ok=False,parents=True)
    groups,raw=extract(archive)
    results, decisions, outcomes, daily = {},[],[],[]
    for lot in (P["primary_lot_usd"],P["secondary_lot_usd"]):
        for scenario in SCENARIOS:
            result=assess(model_rows(groups,lot,scenario),lot,scenario,decisions,outcomes,daily)
            results[f"{lot}:{scenario}"]=result
    for name,rows in [("decisions",decisions),("outcomes",outcomes)]:
        pq.write_table(pa.Table.from_pylist(rows),out/f"{name}.parquet")
    with (out/"daily.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["lot","scenario","method","utc","policy_cash_delta",
                                           "random_mean_cash_delta","paired_cash_delta","wait_cash_delta"])
        writer.writeheader()
        writer.writerows(daily)
    for name,obj in [("aggregate",results),("manifest",dict(protocol=CFG,
                       protocol_sha256=data.sha(HERE/"protocol.json"), input_sha256=data.sha(archive),
                       source_windows=raw, release=BLOCK))]:
        (out/f"{name}.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
    return results


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    run(args.archive,args.out)


if __name__=="__main__":
    main()
