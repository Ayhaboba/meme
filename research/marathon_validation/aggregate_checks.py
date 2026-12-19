"""Screen staged aggregate reports for bookkeeping and marketing errors.

This never reads raw trades or selects a policy. It accepts known report schemas
from the three independent marathon workers; a passing row is just consistent.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def ledgers(record):
    for phase in ("test","validation","outer_shadow_fixed_formula","outer_frozen_policy","validation_policy_gate"):
        reading=record.get(phase)
        if not isinstance(reading,dict):
            continue
        for mode in ("base","adverse","ties_adverse"):
            account=reading.get(mode)
            if isinstance(account,dict) and "counts" in account:
                yield phase, mode, account


def inspect_report(data):
    fields = [k for k in ("results","experiments","records") if k in data]
    if len(fields)!=1 or not isinstance(data[fields[0]],list):
        raise ValueError("unrecognized report schema")
    records=data[fields[0]]
    out=Counter()
    bad=[]
    for row in records:
        name=row.get("experiment_id",row.get("algorithm"))
        out["records_seen"]+=1
        if row.get("status")!="scored":
            out["non_scored"]+=1
            continue
        out["scored"]+=1
        for phase,mode,ledger in ledgers(row):
            out["ledgers_checked"]+=1
            c=ledger["counts"]
            fail=None
            if c["attempts"]!=c["buys"]+c["no_fill"]:
                fail="attempt_funnel"
            elif c["buys"]!=c["priced_exits"]+c["unknown"]:
                fail="buy_funnel"
            elif c["signals"]!=c["busy"]+c["attempts"]+c["insufficient_cash"]:
                fail="signal_funnel"
            elif abs(ledger["locked_principal_usd"]-.75*c["unknown"])>1e-8:
                fail="locked_principal"
            elif abs(ledger["free_usd"]-(20+ledger["priced_pnl_usd"]-ledger["locked_principal_usd"]
                                       -ledger["known_cost_on_other_attempts_usd"]))>1e-8:
                fail="cash_account_identity"
            if fail:
                bad.append({"id":name,"phase":phase,"mode":mode,"defect":fail})
        phase=row.get("test") or row.get("outer_frozen_policy") or {}
        basic=phase.get("base",{})
        c=basic.get("counts",{})
        random=phase.get("matched_random")
        if not c:
            out["no_outer_account"]+=1
            continue
        out["outer_no_signals" if not c["signals"] else "outer_nonempty_signals"]+=1
        if c["priced_exits"]:
            out["outer_at_least_one_priced_exit"]+=1
        if basic["free_usd"]>20+1e-8:
            out["outer_base_above_wait"]+=1
        if isinstance(random,dict):
            if not c["signals"] or not random.get("alternative_rows"):
                out["unsupported_random_snapshot"]+=1
            elif random.get("strata_with_no_alternative"):
                out["partially_matched_random_snapshot"]+=1
            else:
                out["fully_matched_random_snapshot"]+=1
            if phase.get("matched_strict") and random.get("strata_with_no_alternative"):
                bad.append({"id":name,"phase":"outer","defect":"strict_claim_with_saturated_stratum"})
    return {"counts":dict(out),"accounting_defects":bad}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs",nargs="+",type=Path)
    args=parser.parse_args()
    print(json.dumps({file.name:inspect_report(json.loads(file.read_text())) for file in args.inputs},
                     allow_nan=False,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
