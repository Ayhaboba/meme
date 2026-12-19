"""Chronological research baseline for archived Pump.fun SOL curves only.

This intentionally does not generate live weights. Existing Cented-Mint archive
days were already researched and results are calibration, not release evidence.
"""
import argparse
from bisect import bisect_left
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gzip
import io
import json
from itertools import groupby
from math import isfinite, log1p
from pathlib import Path
import zipfile

from oracle import np
from neural import buy, sell
from strategy import SIZE

LOOKBACK, DELAY, HOLD, GRACE = 15, 2, 5, 3
LABEL_SPAN = DELAY + HOLD + GRACE
THRESHOLDS = (0., .05, .10, .20)
FEATURES = ('trades', 'buy_volume_share', 'return_15s', 'volume', 'unique_buyers', 'reserve_sol')
FILES = ('july.csv.gz', 'earlier.csv.gz', 'pump.csv.gz')


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def first_signal(tape, start, end, entry_grace=0):
    """First eligible active second; only its own closed 15s window is visible."""
    left = right = 0
    for t, group in groupby(tape, key=lambda row: row[0]):
        right += sum(1 for _ in group)
        if t < start + LOOKBACK:
            continue
        if t + LABEL_SPAN + entry_grace >= end:
            break
        while tape[left][0] <= t - LOOKBACK:
            left += 1
        if right-left < 8:
            continue
        window = tape[left:right]
        buyers = {row[1] for row in window if row[2] and row[1]}
        if len(buyers) < 3:
            continue
        volume = sum(row[3] for row in window)
        share = sum(row[3] for row in window if row[2]) / volume
        return t, (log1p(len(window)), share, window[-1][5]/window[0][5]-1.,
                   log1p(volume), log1p(len(buyers)), log1p(window[-1][4]))
    return None


def outcome(tape, signal, entry_grace=0):
    due = signal + DELAY
    i = bisect_left(tape, (due,))
    if i == len(tape) or tape[i][0] > due+entry_grace:
        return 'no_entry', 0.
    entry = tape[i]
    target = entry[0] + HOLD
    j = bisect_left(tape, (target,))
    if j == len(tape) or tape[j][0] > target + GRACE:
        return 'unknown_exit', -SIZE
    out = tape[j]
    return 'priced', sell(buy(SIZE, entry[4], entry[4]/entry[5]), out[4], out[4]/out[5])-SIZE


def read_book(path):
    tapes = defaultdict(list)
    lo, hi, count = 10**20, 0, 0
    with zipfile.ZipFile(path) as archive:
        for name in FILES:
            result = defaultdict(list)
            candidates = [m for m in archive.namelist() if m.endswith('/data/'+name)]
            if len(candidates) != 1:
                raise ValueError(f'expected exactly one data/{name}')
            lo, hi, count = 10**20, 0, 0
            with archive.open(candidates[0]) as blob, gzip.GzipFile(fileobj=blob) as raw:
                for row in csv.DictReader(io.TextIOWrapper(raw)):
                    if row['side'] not in ('buy','sell'):
                        raise ValueError("unexpected trade side")
                    t = int(row['ts'])
                    q, r, p = (float(row[k]) for k in ('amount_sol','reserve_sol','price_sol'))
                    if not all(isfinite(x) and x > 0 for x in (q,r,p)) or not row['mint']:
                        continue
                    lo, hi = min(t,lo), max(t,hi)
                    count += 1
                    result[row['mint']].append((t,row['wallet'],row['side']=='buy',q,r,p))
            for tape in result.values():
                tape.sort(key=lambda t: t[0])
            if not count:
                raise ValueError(f'empty normalized archive cohort {name}')
            tapes[name]=(lo,hi+1,count,result)
    return tapes


def opportunities(tapes, start, end, exclude=frozenset(), entry_grace=0):
    rows=[]
    for mint, tape in tapes.items():
        if mint in exclude:
            continue
        signal=first_signal(tape,start,end,entry_grace)
        if signal is not None:
            t,features=signal
            rows.append((mint,t,features,*outcome(tape,t,entry_grace)))
    return sorted(rows, key=lambda row: (row[1],row[0]))


def fit(rows):
    x=np.array([row[2] for row in rows]); y=np.array([row[-1] for row in rows])
    mu=x.mean(0); scale=x.std(0); scale[scale<1e-8]=1.
    z=np.clip((x-mu)/scale,-5,5)
    reg=np.eye(z.shape[1])*10.
    beta=np.linalg.solve(z.T@z+reg,z.T@(y-y.mean()))
    return mu,scale,beta,y.mean()


def predict(model,rows):
    mu,scale,beta,intercept=model
    x=np.array([row[2] for row in rows])
    return np.clip((x-mu)/scale,-5,5)@beta+intercept


def measure(rows, selected):
    selected=[r for r,use in zip(rows,selected,strict=True) if use]
    priced=[r[-1] for r in selected if r[-2]=='priced']
    unknown=sum(r[-2]=='unknown_exit' for r in selected)
    stress=sum(priced)-SIZE*unknown
    no_entry=sum(r[-2]=='no_entry' for r in selected)
    return dict(attempts=len(selected),fills=len(priced)+unknown,priced=len(priced),unknown=unknown,
                no_entry=no_entry,known_pnl_usd=sum(priced),stress_pnl_usd=stress,
                stress_usd_per_opportunity=stress/len(rows),
                stress_usd_per_fill=stress/(len(priced)+unknown) if priced or unknown else None)


def evaluate(books, entry_grace=0):
    stages=[]; seen=set(); prior_end=None
    for name in FILES:
        start,end,count,tapes=books[name]
        if prior_end is not None and start < prior_end:
            raise ValueError('archives overlap in clock time')
        opportunities_=opportunities(tapes,start,end,seen,entry_grace)
        if not opportunities_:
            raise ValueError('empty cohort after warmup and overlap exclusion')
        stages.append((opportunities_,dict(file=name,raw_rows=count,mints=len(tapes),
            excluded_repeated_mints=len(seen.intersection(tapes)),from_utc=utc(start),
            through_exclusive_utc=utc(end),opportunities=len(opportunities_))))
        seen.update(tapes)
        prior_end=end
    train,valid,test=[rows for rows,_ in stages]
    model=fit(train)
    pred=predict(model,valid)
    # Choose the highest validation net stress; WAIT wins equal-or-negative returns.
    trials={threshold:measure(valid,pred>threshold) for threshold in THRESHOLDS}
    pick=max(THRESHOLDS,key=lambda h:(trials[h]['stress_pnl_usd'],h))
    chosen=pick if trials[pick]['stress_pnl_usd']>0 else None
    test_pred=predict(model,test)
    chosen_test=test_pred>chosen if chosen is not None else np.zeros(len(test),dtype=bool)
    return dict(venue='Pump.fun SOL curve',scope='historical calibration only; archive reused',
        execution=dict(size_usd=SIZE,delay_seconds=DELAY,entry_grace_seconds=entry_grace,hold_seconds=HOLD,exit_grace_seconds=GRACE,
            initial_warmup_seconds=LOOKBACK,purge_seconds=LABEL_SPAN+entry_grace),
        cohorts={key:meta for key,(_,meta) in zip(('train','validation','test'),stages,strict=True)},
        frozen_policy='WAIT' if chosen is None else {'ridge_cutoff_usd':chosen},
        validation_trials=trials, validation_fixed=measure(valid,[True]*len(valid)),
        test={'wait':measure(test,[False]*len(test)),
              'fixed_first_eligible':measure(test,[True]*len(test)),
              'ridge_raw_positive_diagnostic_only':measure(test,test_pred>0.),
              'validation_chosen_policy':measure(test,chosen_test)},
        method='One decision per mint, independent opportunities, not a simultaneous portfolio; missing exit is a separate full-stake stress assumption. New days and prospective latency are untested. PumpSwap training disabled without venue-specific tape.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,help='Cented-Mint archive with archived Pump.fun tapes')
    parser.add_argument('--entry-grace',type=int,choices=(0,2),default=0,
        help='additional waiting for an entry quote; 2 is a separate sensitivity run')
    args=parser.parse_args()
    print(json.dumps(evaluate(read_book(args.archive),args.entry_grace),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
