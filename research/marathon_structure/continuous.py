"""Accounting sensitivity only: keep v3 signals but stop restarting daily cash."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from research.marathon_structure import calendar, run as structure
from research.sequence_retrain import run as harness


def unchanged_signal_cash(signals, flags):
    """Daily signal inputs remain fixed. A single UNKNOWN blocks later days."""
    selected=calendar.order([r for rows in signals for r in rows])
    return calendar.summarize_account(selected,flags)


def audit(corpus, report):
    rr=json.loads(Path(report).read_text())
    rows,_,digest=harness.load_records(corpus)
    expected=calendar.SPEC["source_sha"]
    protocol_sha=sha256(calendar.SPEC_PATH.read_bytes()).hexdigest()
    amendment_sha=sha256(calendar.AMENDMENT_PATH.read_bytes()).hexdigest()
    if digest!=expected or (rr["source_sha"],rr["protocol_sha"],rr["amendment_sha"])!=(expected,protocol_sha,amendment_sha):
        raise ValueError("unapproved input or report without the midnight correction")
    documented={q["experiment_id"]:q for q in rr["experiments"]}
    if len(documented)!=rr["planned"]:
        raise ValueError("policy report incomplete or duplicate")
    flags=structure.read_flags(corpus)
    fo=calendar.prepared_folds(rows)
    out={"source_sha":digest,"amendment_sha":amendment_sha,"publication":"diagnostic_only",
         "economics":"unchanged daily signal masks, $20 once, UNKNOWN never released across days",
         "reused_archive":True,"policies":[]}
    for i,k in enumerate(calendar.SPEC["signal_mechanisms"]):
        prepared=[]
        for fi,(day,matching,marks,past,m,_) in enumerate(fo):
            vals=past[:,i]
            available=vals[np.isfinite(vals)]
            if len(available)<calendar.SPEC["min_support"]:
                continue
            q=float(np.quantile(available,calendar.SPEC["quantile"]))
            supported=[r for r,z in zip(matching,marks[:,i],strict=True) if np.isfinite(z)]
            raw=[r for r,z in zip(matching,marks[:,i],strict=True) if np.isfinite(z) and z>q]
            paths,strict,n=calendar.matched_raw(supported,raw,calendar.SPEC["seed"]+i*10+fi,
                                              calendar.SPEC["matched_paths_per_policy_fold"])
            prepared.append((m,raw,paths))
        for name in calendar.CONFIGS:
            recipe=f"struct.v3.{k}.{name}"
            first=documented[recipe]
            sig=[calendar.dispatch(raw,name,m) for m,raw,_ in prepared]
            if structure.digest([[r.id for r in rs] for rs in sig])!=first.get("prediction_sha"):
                raise ValueError(f"{recipe}: failed to reproduce the corrected daily masks")
            daily=first["fold_results"]
            joined=unchanged_signal_cash(sig,flags)
            ref=[]
            n=calendar.SPEC["matched_paths_per_policy_fold"]
            if any(trials for _,_,trials in prepared):
                for ix in range(n):
                    ref.append(unchanged_signal_cash([calendar.dispatch(trials[ix],name,m)
                               for m,_,trials in prepared if trials],flags))
            keys=("base","adverse","tie_adverse")
            out["policies"].append({"experiment_id":recipe,"matched_strict":first["matched_strict"],
                "reset_minus_wait":{ks:sum(f["candidate"][ks]["free_usd"]-20 for f in daily if "candidate" in f) for ks in keys},
                "continuous":joined,
                "random_continuous":{ks:calendar.stats([u[ks]["free_usd"] for u in ref]) for ks in keys} if ref else None})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus")
    p.add_argument("corrected_calendar_report")
    p.add_argument("--out",required=True)
    a=p.parse_args()
    structure.write_json(a.out,audit(a.corpus,a.corrected_calendar_report))
