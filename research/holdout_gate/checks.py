"""Acceptance-rule examples, not a simulator. No reader for holdout returns."""
from dataclasses import dataclass, replace
from datetime import date
import json
from pathlib import Path
import random

P = json.loads((Path(__file__).with_name("protocol.json")).read_text())
S, T = P["sample"], P["statistics"]
MICRO = 1_000_000
START = P["account"]["start_cents"] * 10_000
STAKE = P["account"]["lot_cents"] * 10_000

def require(test, reason):
    if not test:
        raise ValueError(reason)

@dataclass(frozen=True)
class PathSummary:
    day_cash_changes: tuple  # µUSD changes of the same unreset funded account
    buys: int
    unknown: int
    known_net: int
    paid_unknown_cost: int = 0

def check_path(a, days, matched):
    require(isinstance(a, PathSummary), "expected a chronological path summary")
    require(len(a.day_cash_changes)==days and all(type(x) is int for x in a.day_cash_changes), "daily cash changes")
    require(all(type(x) is int for x in (a.buys,a.unknown,a.known_net,a.paid_unknown_cost)), "integer µUSD and counts required")
    require(0<=a.unknown<=min(1,a.buys) and a.buys<=matched, "impossible single-position counts")
    require(a.paid_unknown_cost>=0 and (a.unknown or not a.paid_unknown_cost), "unknown-position costs")
    require(a.buys!=a.unknown or a.known_net==0, "profit without priced close")
    require(sum(a.day_cash_changes)==a.known_net-STAKE*a.unknown-a.paid_unknown_cost, "cash, P&L and locks do not reconcile")
    cash=START
    for v in a.day_cash_changes:
        cash+=v
        require(cash>=0,"negative free cash")
    return sum(a.day_cash_changes)

@dataclass(frozen=True)
class Scenario:
    dates: tuple
    proposals: int
    matched: int
    best_priced_gain: int  # max(0, largest candidate net priced gain)
    candidate: PathSummary
    fixed: PathSummary
    random_paths: tuple   # fixed seeds 14000, ..., 14399, no componentwise medians

def paired_lower(values, block):
    """Lower endpoint in µUSD/day; moving blocks of paired UTC-day increments, no wrapping."""
    n=len(values)
    require(n>=block>=1,"block too long")
    rng=random.Random(T["seed"])
    samples=[]
    for _ in range(T["paired_draws"]):
        s,count=0,0
        while count<n:
            start=rng.randrange(n-block+1)
            take=min(block,n-count)
            s+=sum(values[start:start+take]); count+=take
        samples.append(s/n)
    samples.sort()
    # Deterministic empirical lower endpoint (no interpolation).
    return samples[int((len(samples)-1) * T["lower_percentile"]/100)]

def one(s):
    dates=tuple(date.fromisoformat(x) for x in s.dates)
    require(dates and all((b-a).days==1 for a,b in zip(dates, dates[1:])), "supply all consecutive calendar dates in order")
    require(all(type(x) is int for x in (s.proposals,s.matched,s.best_priced_gain))
            and 0<=s.matched<=s.proposals and s.best_priced_gain>=0, "invalid schedule or winner")
    require(len(s.random_paths)==S["random_accounts"], "400 frozen random accounts required")
    paths=(s.candidate,s.fixed,*s.random_paths)
    for a in paths:
        check_path(a,len(dates),s.matched)
    require(s.candidate.buys>s.candidate.unknown or not s.best_priced_gain, "winner without a priced close")
    require(s.candidate.known_net<=s.best_priced_gain*(s.candidate.buys-s.candidate.unknown), "largest winner inconsistent with priced net")
    # Convert whole paths to a random-mean comparator, not a fabricated median account.
    means=tuple(sum(day)/len(s.random_paths) for day in zip(*(p.day_cash_changes for p in s.random_paths)))
    controls={"WAIT":(0,)*len(dates),"fixed":s.fixed.day_cash_changes,"random_mean":means}
    support=[]
    if len(dates)<S["fresh_utc_days_min"]: support.append("insufficient_fresh_dates")
    if s.candidate.buys<S["buys_min_per_scenario"]: support.append("insufficient_candidate_buys")
    if not s.proposals or s.matched/s.proposals<S["matched_fraction_min"]: support.append("low_preoutcome_match_share")
    if s.candidate.buys and s.candidate.unknown/s.candidate.buys>S["unknown_fraction_max"]: support.append("too_many_unpriced_candidate_exits")
    if any(p.unknown for p in paths[1:]): support.append("unbounded_unpriced_control")
    out={"priced_net_microUSD":s.candidate.known_net,"locked_principal_microUSD":STAKE*s.candidate.unknown,
         "free_cash_microUSD":START+sum(s.candidate.day_cash_changes),
         "zero_recovery_net_microUSD":sum(s.candidate.day_cash_changes)}
    # Insufficient support is NOT an economic rejection, even if cash is poor.
    if support:
        return {**out,"decision":"INSUFFICIENT_EVIDENCE","reasons":support}
    fail=[]; uncertain=[]; endpoints={}
    for name,q in controls.items():
        delta=[a-b for a,b in zip(s.candidate.day_cash_changes,q)]
        if sum(delta)<=0: fail.append("not_above_"+name)
        if sum(delta)-s.best_priced_gain<=0: fail.append("not_robust_without_best_vs_"+name)
        lo={str(b):paired_lower(delta,b) for b in T["block_days"]}
        endpoints[name]=lo
        if min(lo.values())<=0: uncertain.append("nonpositive_block_lower_vs_"+name)
    return {**out,"decision":"FAIL_ECONOMIC_SCREEN" if fail else "INSUFFICIENT_EVIDENCE" if uncertain else "MEETS_NUMERIC_SCREEN",
            "reasons":fail+uncertain,"paired_lower_microUSD_per_day":endpoints}

def screen(sc):
    require(set(sc)==set(P["scenarios"]),"base and adverse required")
    require(sc["base"].dates==sc["adverse"].dates and
            (sc["base"].proposals,sc["base"].matched)==(sc["adverse"].proposals,sc["adverse"].matched),
            "different calendar or pre-entry cohort; never match after fills")
    rows={k:one(v) for k,v in sc.items()}
    return {"source":"SYNTHETIC_RULE_TEST_ONLY","scenarios":rows,"pass_both":
            all(v["decision"]=="MEETS_NUMERIC_SCREEN" for v in rows.values()),"promote":False,"open_outcomes":False}

def example():
    dates=tuple(f"2099-01-0{i}" for i in range(1,6))
    def path(d):
        return PathSummary((d,)*5,1000,0,d*5)
    controls=tuple(path((k%5-2)*500) for k in range(S["random_accounts"]))
    return {k:Scenario(dates,2000,1500,10000,path(v),path(5000),controls)
            for k,v in (("base",60000),("adverse",40000))}

def demo():
    sc=example()
    positive=screen(sc)
    a=sc["adverse"].candidate
    # Known green, but unresolved last principal costs 0.75 plus 0.001 paid.
    unknown=replace(a,unknown=1,paid_unknown_cost=1000,
                    day_cash_changes=(*a.day_cash_changes[:-1],a.day_cash_changes[-1]-STAKE-1000))
    stressed=screen({**sc,"adverse":replace(sc["adverse"],candidate=unknown)})
    return {"invented_dates_only":True,"positive_fixture":positive,"locked_fixture":stressed,
            "promote":False,"open_outcomes":False}
