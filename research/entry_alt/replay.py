"""EA-01: exploratory causal-proxy replay; never sends orders."""
import argparse
from bisect import bisect_left
from collections import defaultdict
from csv import DictReader
import gzip
from hashlib import file_digest
from io import TextIOWrapper
from itertools import groupby
import json
import math
from pathlib import Path
import random
from statistics import median
import zipfile

PIN = "3732459dda85e3ecc78f69894043f1779290b1a64b93148f0fb588eb3668d1c9"
MEMBER = "Cented-Mint/data/july.csv.gz"
CUTOFF = 1783987200
START, STAKE, SOL, RATE = 20., .75, 57.75, .0125
SCENARIOS = {"base": (2, 0, .00013, .0025), "adverse": (3, 1, .00026, .005)}
SEED = 101


def read_book(path):
    with open(path, "rb") as f:
        if file_digest(f, "sha256").hexdigest() != PIN:
            raise ValueError("unapproved archive")
    book = defaultdict(list)
    with zipfile.ZipFile(path) as z, z.open(MEMBER) as member, gzip.GzipFile(fileobj=member) as raw:
        for row in DictReader(TextIOWrapper(raw)):
            v, x, p = (float(row[k]) for k in ("amount_sol", "reserve_sol", "price_sol"))
            if not (row["mint"] and row["side"] in ("buy", "sell") and
                    all(math.isfinite(a) and a > 0 for a in (v, x, p))):
                continue
            book[row["mint"]].append((int(row["ts"]), row["wallet"], row["side"] == "buy", v, x, p))
    for tape in book.values():
        tape.sort(key=lambda r:r[0])
    return book


def churn(rows):
    by_wallet = defaultdict(lambda: [0., 0.])
    for _, wallet, buy, amount, *_ in rows:
        if not wallet:
            return None
        by_wallet[wallet][not buy] += amount
    gross = sum(a + b for a,b in by_wallet.values())
    return 2 * sum(min(a,b) for a,b in by_wallet.values()) / gross


def pool_key(rows, age):
    if len(rows) < 4 or not 10 <= age <= 80:
        return None
    if len({r[2] for r in rows}) != 2:
        return None
    vol = sum(r[3] for r in rows)
    net = sum(r[3] if r[2] else -r[3] for r in rows) / vol
    if net <= 0:
        return None
    last = {r[4:] for r in rows if r[0] == rows[-1][0]}
    c = churn(rows)
    if len(last) != 1 or c is None:
        return None
    x, _ = next(iter(last))
    return (int(x//10), len(rows)>=6, len(rows)>=10, net>.5, age//20), c


def schedule(book):
    hi = max(r[-1][0] for r in book.values())
    times = defaultdict(lambda: defaultdict(lambda:[[],[]]))
    eligibility = defaultdict(int)
    for mint, tape in book.items():
        first = tape[0][0]
        for k, rows_ in groupby(tape,key=lambda r:r[0]//5):
            t = (k+1)*5
            if t < CUTOFF or t+13 > hi:
                continue
            m = pool_key(list(rows_), t-first)
            if m is None:
                continue
            key, c = m
            eligibility["eligible"] += 1
            if c == 0:
                times[t][key][0].append(mint)
                eligibility["zero_churn"] += 1
            elif c >= .2:
                times[t][key][1].append(mint)
                eligibility["high_churn"] += 1
    picks, ready = [],0
    for t, groups in sorted(times.items()):
        eligible = [(m, tuple(sorted(high))) for low, high in groups.values() if high for m in low]
        eligibility["potential_matched_low"] += len(eligible)
        if eligible and t >= ready:
            m, high = min(eligible)
            picks.append((t,m,high))
            ready=t+15
    return picks,dict(eligibility)


def quote(tape, earliest, latest):
    i=bisect_left(tape,(earliest,))
    if i == len(tape) or tape[i][0] > latest:
        return None
    ts=tape[i][0]
    j=bisect_left(tape,(ts+1,))
    points={row[4:] for row in tape[i:j]}
    if len(points)!=1:
        return None
    x,p=next(iter(points))
    return ts,x,x/p


def execution(tape,t,params):
    entry_delay, exit_delay, fee, slip = params
    e=quote(tape,t+entry_delay,t+entry_delay+1)
    if e is None:
        return "miss",0.
    ts,x,y=e
    out=quote(tape,ts+5+exit_delay,ts+8+exit_delay)
    if out is None:
        return "unknown",-STAKE
    cash=(STAKE/SOL-fee)/(1+RATE)
    acquired=y*cash/(x+cash)*(1-slip)
    _,x,y=out
    proceeds=max(0.,x*acquired/(y+acquired)*(1-RATE)*(1-slip)-fee)*SOL
    return "priced",proceeds-STAKE


def ledger(results):
    cash=START; peak=START; maxdd=0.; settled=0.; lock=0.; counts=defaultdict(int)
    for status,pnl in results:
        if lock:
            counts["blocked_unknown"]+=1
            continue
        if cash+1e-12<STAKE:
            counts["blocked_cash"]+=1
            continue
        counts["attempts"]+=1
        counts[status]+=1
        if status=="unknown":
            lock=STAKE
            cash-=lock
        elif status=="priced":
            settled+=pnl
            cash+=pnl
        peak=max(peak,cash)
        maxdd=max(maxdd,1.-cash/peak)
    return dict(counts,available_cash=cash,stress_pnl=cash-START,known_pnl=settled,locked=lock,stress_drawdown=maxdd)


def block_ci(diff):
    blocks=defaultdict(list)
    for t,value in diff:
        blocks[t//1800].append(value)
    sums=[(sum(v),len(v)) for v in blocks.values()]
    if not sums:
        return {"blocks":0,"mean":None,"interval":None}
    avg=sum(s for s,n in sums)/sum(n for s,n in sums)
    if len(sums)<2:
        return {"blocks":len(sums),"mean":avg,"interval":None}
    rng=random.Random(SEED)
    values=[]
    for _ in range(4000):
        draws=rng.choices(sums,k=len(sums))
        values.append(sum(s for s,n in draws)/sum(n for s,n in draws))
    values.sort()
    return {"blocks":len(sums),"mean":avg,"interval":[values[100],values[3900]]}


def evaluate(book):
    chosen,coverage=schedule(book)
    out={"events":sum(map(len,book.values())),"mints":len(book),"coverage":coverage,"matched_slots":len(chosen),"WAIT":START}
    if not chosen:
        out.update(status="insufficient_common_support", candidate_executed=0, random_paths=None, paired_effect=None)
        return out
    for name,p in SCENARIOS.items():
        rows=[]
        for t,m,other in chosen:
            policy=execution(book[m],t,p)
            controls=[execution(book[a],t,p) for a in other]
            rows.append((t,policy,controls))
        rng=random.Random(SEED)
        draws=[]
        for _ in range(1000):
            draws.append(ledger(rng.choice([s,*a]) for t,s,a in rows)["available_cash"])
        draws.sort()
        out[name]=dict(candidate=ledger(s for t,s,a in rows),random_cash_p025_median_p975=[draws[25],median(draws),draws[975]],
            paired_vs_high_churn=block_ci((t,s[1]-sum(r[1] for r in a)/len(a)) for t,s,a in rows),
            paired_vs_uniform_random=block_ci((t,s[1]-(s[1]+sum(r[1] for r in a))/(1+len(a))) for t,s,a in rows))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    print(json.dumps(evaluate(read_book(p.parse_args().archive)),indent=2,allow_nan=False))
