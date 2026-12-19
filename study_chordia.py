"""One frozen Pump.fun analogue of Chordia & Subrahmanyam (2004), §3.1 & Table 7."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import json
from itertools import groupby
from math import log
from pathlib import Path

from execution_matrix import verify_source
from neural import buy, sell
from walk_forward import FILES, np, read_book, utc

BAR, CUTOFF, TAIL = 5, 1783987200, 12  # 2026-07-14 00:00 UTC
STAKE, START, SEED, DRAWS = .75, 20., 2004, 400


def imbalance(nbuy, nsell, vbuy, vsell):
    return ((nbuy-nsell)/(nbuy+nsell), (vbuy-vsell)/(vbuy+vsell))


def bars(tape, lo, hi):
    """Completed [end−5,end) seconds. Ignore partial coverage at boundaries."""
    prev=None
    for k,g in groupby(tape,key=lambda r:r[0]//BAR):
        rows=list(g)
        end=(k+1)*BAR
        vbuy=sum(r[3] for r in rows if r[2])
        vsell=sum(r[3] for r in rows if not r[2])
        nb=sum(r[2] for r in rows)
        nn,nv=imbalance(nb,len(rows)-nb,vbuy,vsell)
        close=rows[-1][5]
        if end-BAR>=lo and end+TAIL<hi and len(rows)>=3:
            delta=log(close/prev[1]) if prev is not None and prev[0]==end-BAR else None
            yield end,nn,nv,rows[-1][4],delta
        prev=end,close


def depth(x):
    return bisect_right((35,45,65,90),x)


def setup(tapes, lo, hi):
    train=[]; timed=defaultdict(list); pairs=[]
    for mint,tape in tapes.items():
        past=None
        for t,nn,nv,liq,change in bars(tape,lo,hi):
            if t<=CUTOFF:
                train.append((nn,nv))
            elif t-BAR>=CUTOFF:
                timed[t].append((mint,nn,nv,liq))
                if past is not None and past[0]==t-BAR and past[0]>CUTOFF:
                    pairs.append((past[1],nn,past[2],nv,change))
            past=(t,nn,nv)
    if not train or not timed:
        raise ValueError('fixed cutoff does not leave both calibration and test bars')
    return np.std(np.array(train),axis=0,ddof=1),len(train),timed,pairs


def strict_quote(tape, earliest, latest):
    i=bisect_left(tape,(earliest,))
    return tape[i] if i<len(tape) and tape[i][0]<=latest else None


def carried_quote(tape, clock, max_age=2):
    i=bisect_left(tape,(clock,))-1
    return tape[i] if i>=0 and clock-tape[i][0]<=max_age else None


def execution(tape,t,mode):
    if mode=='strict':
        entry=strict_quote(tape,t+2,t+3)
        out=strict_quote(tape,entry[0]+5,entry[0]+8) if entry else None
    else:
        entry=carried_quote(tape,t+2)
        out=carried_quote(tape,t+7) if entry else None
    if entry is None:
        return 'no_entry',None
    if out is None:
        return 'unknown_exit',None
    q=buy(STAKE,entry[4],entry[4]/entry[5])
    return 'priced',sell(q,out[4],out[4]/out[5])-STAKE


def schedule(d, col, threshold):
    """Select strongest contemporaneously eligible bar. No outcome used to schedule."""
    slots=[]; busy=0; raw=0; no_alt=0
    for t, pool in sorted(d.items()):
        results=[r for r in pool if r[col]>threshold]
        if not results:
            continue
        raw+=1
        if t<busy:
            continue
        winner=max(results,key=lambda r:(r[col],r[0]))
        others=sorted(r[0] for r in pool if r[0]!=winner[0] and depth(r[3])==depth(winner[3]))
        if not others:
            no_alt+=1
        slots.append((t,winner[0],others))
        busy=t+TAIL
    return slots,{'raw_signal_seconds':raw,'scheduled':len(slots),'unmatched_slots':no_alt}


def ledger(trades, capture=False, finite=True, *, allow_unresolved=False, capture_fates=False):
    """One position maximum on funded paths; no observed exit means still open.

    Independent opportunity sums and the explicit legacy diagnostic are not
    eligible single-position portfolios. Stress marking never frees a position.
    """
    cash=START; known_net=unknown=attempts=priced=no_entry=blocked=unresolved_blocked=0
    points=[]; peak=START; max_dd=0.
    first_unknown_decision_second=None
    fates=[] if capture_fates else None
    for t,status,pnl in trades:
        if status not in ('no_entry','priced','unknown_exit'):
            raise ValueError(f'unknown execution status: {status}')
        if finite and unknown and not allow_unresolved:
            unresolved_blocked+=1
            if capture_fates: fates.append((t, 'blocked_unresolved'))
            continue
        if finite and cash+1e-10<STAKE:
            blocked+=1
            if capture_fates: fates.append((t, 'blocked_budget'))
            continue
        attempts+=1
        if capture_fates: fates.append((t, status))
        if status=='no_entry':
            no_entry+=1
            continue
        if status=='priced':
            priced+=1
            known_net+=pnl
            cash+=pnl
        else:
            unknown+=1
            cash-=STAKE
            if first_unknown_decision_second is None:
                first_unknown_decision_second=t
        peak=max(peak,cash)
        max_dd=max(max_dd,1.-cash/peak)
        if capture:
            points.append((t+TAIL,known_net,cash))  # log after the entire quote window
    result=dict(attempts=attempts,priced=priced,unknown=unknown,no_entry=no_entry,cash_blocked=blocked,
        unresolved_blocked=unresolved_blocked,first_unknown_decision_second=first_unknown_decision_second,
        known_pnl_usd=known_net,unknown_locked_usd=STAKE*unknown,stress_pnl_usd=cash-START,
        stress_cash_usd=cash,stress_drawdown=max_dd,series=points)
    if capture_fates: result['slot_fates']=fates
    return result


def stress_value(status, pnl):
    if status == 'priced':
        return pnl
    if status == 'unknown_exit':
        return -STAKE
    if status == 'no_entry':
        return 0.
    raise ValueError(f'unknown execution status: {status}')


def delta_interval(signal, alternatives):
    # Compare against the exact conditional mean of uniform matched random,
    # not a single lucky/unlucky control draw. Before finite-budget stop.
    bucket=defaultdict(lambda:[0,0.])
    for (t,status,pnl), others in zip(signal,alternatives,strict=True):
        if not others or any(u != t for u,_,_ in others):
            raise ValueError('control must be nonempty and clock-matched')
        block=bucket[t//900]
        block[0]+=1
        block[1]+=stress_value(status,pnl)-sum(stress_value(r,q) for _,r,q in others)/len(others)
    z=np.array(list(bucket.values()))
    if len(z)<2:
        return {'blocks':len(z),'mean':float(z[:,1].sum()/z[:,0].sum()) if len(z) else None,'low':None,'high':None}
    rng=np.random.default_rng(SEED)
    sample=z[rng.integers(len(z),size=(4000,len(z)))]
    low,high=np.quantile(sample[:,:,1].sum(1)/sample[:,:,0].sum(1),[.025,.975])
    return {'blocks':len(z),'mean':float(z[:,1].sum()/z[:,0].sum()),'low':float(low),'high':float(high)}


def run_policy(tapes,slots,mode,monte_carlo=False):
    cache={}
    def trade(t,m):
        key=(t,m)
        if key not in cache:
            cache[key]=(t,*execution(tapes[m],t,mode))
        return cache[key]
    full=[trade(t,winner) for t,winner,_ in slots]
    pairs=[(t,winner,others) for t,winner,others in slots if others]
    signal=[trade(t,winner) for t,winner,_ in pairs]
    out={'all_signal_continuous':ledger(full,True),'matched_signal_continuous':ledger(signal,True),
        'legacy_multi_unresolved_diagnostic':{'all_signal':ledger(full,allow_unresolved=True),
            'matched_signal':ledger(signal,allow_unresolved=True)},
        'all_signal_independent':ledger(full,finite=False),
        'matched_signal_independent':ledger(signal,finite=False),'matched_slots':len(pairs)}
    if not monte_carlo or not pairs:
        return out
    rng=np.random.default_rng(SEED)
    summaries=[]; sample_series=None
    exact=delta_interval(signal,[[trade(t,m) for m in others] for t,_,others in pairs])
    for i in range(DRAWS):
        random=[trade(t,others[int(rng.integers(len(others)))]) for t,_,others in pairs]
        roll=ledger(random,capture=i==0)
        if i==0:
            sample_series=roll['series']
        summaries.append([roll[k] for k in ('attempts','priced','unknown','known_pnl_usd','stress_pnl_usd')])
    arr=np.array(summaries)
    out.update(random_trials=DRAWS,random_distribution=arr.tolist(),random_sample_series=sample_series,
        random_p05_p50_p95={k:np.quantile(arr[:,i],[.05,.5,.95]).tolist() for i,k in enumerate(
            ('attempts','priced','unknown','known_pnl_usd','stress_pnl_usd'))},
        paired_signal_minus_expected_random_stress_usd_per_slot_95=exact)
    return out


def diagnostics(pairs):
    p=np.array([r for r in pairs if r[-1] is not None])
    if len(p)<2:
        return {'adjacent_pairs':len(p)}
    corr=lambda x,y:float(np.corrcoef(x,y)[0,1])
    return {'adjacent_pairs':len(p),
        'oibnum_lag1_autocorr':corr(p[:,0],p[:,1]),'oibvol_lag1_autocorr':corr(p[:,2],p[:,3]),
        'oibnum_lag_vs_return':corr(p[:,0],p[:,4]),'oibvol_lag_vs_return':corr(p[:,2],p[:,4]),
        'oibnum_current_vs_return':corr(p[:,1],p[:,4]),'oibvol_current_vs_return':corr(p[:,3],p[:,4])}


def evaluate(book):
    lo,hi,count,tapes=book[FILES[0]]
    sd,nprior,timed,pairs=setup(tapes,lo,hi)
    eligible=sum(len(v) for v in timed.values())
    result={'primary':'long-only OIBVOL > 0, strict quote window','archive_role':'reused July calibration',
        'coverage':dict(trades=count,mints=len(tapes),prior_bars=nprior,test_bars=eligible,
            prior_start_utc=utc(lo),cutoff_utc=utc(CUTOFF),end_exclusive_utc=utc(hi),
            test_decision_seconds=len(timed),sd_oibnum=float(sd[0]),sd_oibvol=float(sd[1])),
        'diagnostics':diagnostics(pairs),'wait':ledger([]),'cases':{}}
    for name,col,threshold,mode in (
        ('primary',2,0.,'strict'),('bounded_mark',2,0.,'carry'),
        ('vol_1sd',2,sd[1],'strict'),('vol_2sd',2,2*sd[1],'strict'),
        ('num_positive',1,0.,'strict'),('num_1sd',1,sd[0],'strict'),('num_2sd',1,2*sd[0],'strict')):
        slots,stats=schedule(timed,col,threshold)
        result['cases'][name]={'threshold':float(threshold),**stats,
            **run_policy(tapes,slots,mode,monte_carlo=name in ('primary','bounded_mark'))}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    verify_source(args.archive)
    print(json.dumps(evaluate(read_book(args.archive)),allow_nan=False))


if __name__=='__main__':
    main()
