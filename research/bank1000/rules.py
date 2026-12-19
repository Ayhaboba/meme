"""Re-run the published marathon hypotheses at two explicitly sized paper accounts.

Upstream strategy and feature code is untouched. Only the paper ledger globals and
four bankroll comparisons compiled from the original functions are overridden.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from research.marathon_rules import run as rule, cross_regime, sequential, actor_breadth
from research.marathon_structure import run as structure, sparse, calendar
from research.marathon_execution import bank as execution
from research.sequence_retrain import data, run as harness

CAPITAL = 1000.
PIN_AUG = "17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e"
BANKS = {"A":120,"B":120,"C":72,"D":40,"E":52,"F":48,"G":54,
         "S1":45,"S2":125,"S3":144,"EXEC":46}

def replace_bankroll_comparison(module, name, replacements):
    original=inspect.getsource(getattr(module,name))
    source=original
    for old,new,count in replacements:
        if source.count(old)!=count:
            raise ValueError(f'Unexpected upstream form: {module.__name__}:{name} {old!r}')
        source=source.replace(old,new)
    # Compile into the original module namespace so all registered policy code stays intact.
    exec(compile(source,module.__file__+":bank1000", "exec"),vars(module))

def set_ledger(lot):
    harness.INITIAL_USD=rule.INITIAL_USD=CAPITAL
    harness.LOT_USD=rule.LOT_USD=lot
    for m in (cross_regime,sequential,actor_breadth):
        m.LOT_USD=lot
        m.BANK1000_CAPITAL=CAPITAL
        replace_bankroll_comparison(m,"evaluate",[(">20.",">BANK1000_CAPITAL",1)])
    structure.BANK1000_CAPITAL=CAPITAL
    replace_bankroll_comparison(structure,"evaluate",[("max(20,","max(BANK1000_CAPITAL,",2),
                                  ('>20)','>BANK1000_CAPITAL)',1),
                                  ('"wait_free_usd":20','"wait_free_usd":BANK1000_CAPITAL',1)])

def fingerprints(path):
    def ident(raw):
        # Admission flags, labels, deadlines and proof belong to sizing, not the signal.
        return tuple(raw.get(k) for k in ("id","decision_id","mint","decision_time","source","venue",
                                         "step_times","steps","depth_sol","tier","source_clock","split",
                                         "entry_order_ambiguous","exit_order_ambiguous"))
    with path.open() as f:
        for line in f:
            yield ident(json.loads(line))

def verify_corpus(path,lot,original):
    digest=data.sha(path)
    base=data.sha(original)
    if base not in {PIN_AUG,execution.CORE}:
        raise ValueError("unapproved original corpus digest")
    if lot==.75 and digest!=base:
        raise ValueError("original $0.75 corpus must remain exact")
    if lot==37.5:
        for i,(before,after) in enumerate(zip(fingerprints(original),fingerprints(path),strict=True)):
            if before!=after:
                raise ValueError(f"source/mint/time/features changed at row {i}")
    manifest=json.loads(path.with_suffix(".manifest.json").read_text())
    if (manifest["corpus_sha256"],manifest["execution"]["size_usd"],manifest["fresh_holdout"])!=(digest,lot,False):
        raise ValueError("sizing/manifest/holdout mismatch")
    return digest

def strict_plan(p, lot):
    """Same start and one sticky slot, preserving only each non-risk mechanism."""
    return replace(p,capital=CAPITAL,lot=lot,positions=1,sticky_unknown=True,reset_daily=False)

def original_sensitivity_plan(p,lot):
    """Keep the original exceptions as declared, never mix them with the main case."""
    return replace(p,capital=CAPITAL if p.capital==execution.BASE.capital else p.capital,
                   lot=lot if p.lot==execution.BASE.lot else p.lot)

def execution_bank(original, archive, out, lot):
    if data.sha(archive)!=data.PIN or data.sha(original)!=execution.CORE:
        raise ValueError("need exact pinned archive and original core")
    canonical, rejects, _=harness.load_records(original)
    if rejects:
        raise ValueError("unexpected dropped rows")
    results={q.slug:{"strict":{},"original_exceptions":{}} for q in execution.TRIALS}
    with ZipFile(archive) as z:
        for phase in ("july","earlier","pump"):
            source,tapes,_=data.read_member(z,phase)
            rows=[r for r in canonical if r.source in (phase,source)]
            if len(rows)!={"july":8160,"earlier":6310,"pump":3335}[phase]:
                raise ValueError("missing primary archive cohort")
            # This reproduces the original .75 arithmetic, not proof of available reserves.
            for r in rows:
                o=execution.simulate(tapes[r.mint],r,execution.BASE)
                if (r.status,r.entry_time,r.exit_time)!=(o.status,o.buy,o.sell):
                    raise ValueError("source replay status mismatch")
                if r.net_return is not None and abs((o.credit/execution.BASE.lot-1)-r.net_return)>1e-10:
                    raise ValueError("source replay cash mismatch")
            memo={}
            for q in execution.TRIALS:
                p=strict_plan(q.plan,lot)
                p0=original_sensitivity_plan(q.plan,lot)
                for k,selected in (("strict",p),("original_exceptions",p0)):
                    key=(selected,q.criterion)
                    if key not in memo:
                        memo[key]=execution.execute(rows,tapes,replace(q,plan=selected))
                    results[q.slug][k][phase]=memo[key]
            del tapes
    out.write_text(json.dumps({"count":len(results),"results":results,"lot":lot,"capital":CAPITAL,
                               "only_virtual_reserves":True,"fresh_holdout":False},allow_nan=False))

def run(args):
    a=args
    a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/f"{a.bank}.json"
    protocol=a.out/f"{a.bank}.protocol.json"
    ledger=a.out/f"{a.bank}.events.jsonl"
    if any(p.exists() for p in (target,protocol,ledger)):
        raise ValueError("use a new per-bank destination")
    if a.bank=="EXEC":
        execution_bank(a.original,a.archive,target,a.lot)
        return
    digest=verify_corpus(a.corpus,a.lot,a.original)
    set_ledger(a.lot)
    m=a.corpus.with_suffix(".manifest.json")
    if a.bank in "ABCD":
        rc=rule.evaluate(SimpleNamespace(corpus=a.corpus,manifest=m,frozen=protocol,out=target,
                                         ledger=ledger,bank=a.bank))
        if rc:
            raise ValueError("one or more original rule configurations failed")
    elif a.bank in ("E","F","G"):
        if a.bank=="G":
            actor_breadth.evaluate(a.corpus,m,a.archive,protocol,target,ledger)
        else:
            (cross_regime if a.bank=="E" else sequential).evaluate(a.corpus,m,protocol,target,ledger)
    else:
        # Legacy prereg expected the original label hash; the size-specific digest was
        # independently verified against original identity, source and fresh-holdout flag.
        (structure.PROTOCOL if a.bank=="S1" else sparse.SPEC if a.bank=="S2" else calendar.SPEC)["source_sha"]=digest
        (structure.run if a.bank=="S1" else sparse.execute if a.bank=="S2" else calendar.run)(a.corpus,target,ledger)
    o=json.loads(target.read_text())
    rows=[r for r in o.get("experiments",o.get("results",[])) if r["status"]=="scored"]
    if len(rows)!=BANKS[a.bank]:
        raise ValueError(f"support changed: {len(rows)} vs {BANKS[a.bank]}")
    if a.old is not None:
        orig=json.loads(a.old.read_text())
        old={r["experiment_id"]:r["prediction_sha"] for r in orig.get("experiments",orig.get("results",[])) if r["status"]=="scored"}
        now={r["experiment_id"]:r["prediction_sha"] for r in rows}
        if old!=now:
            raise ValueError(f"frozen selection changed: {sum(old.get(k)!=v for k,v in now.items())}")
    print(f"{a.bank}: {len(rows)} scored; balance {CAPITAL}, lot {a.lot}; never live")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",choices=BANKS,required=True)
    p.add_argument("--lot",type=float,choices=(.75,37.5),required=True)
    for k in ("corpus","original","out","archive"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--old",type=Path)
    run(p.parse_args())
