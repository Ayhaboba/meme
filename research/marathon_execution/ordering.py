"""Bounds using only virtual snapshots at the pinned observed fill seconds."""
from argparse import ArgumentParser
from bisect import bisect_left
from collections import Counter
import json
from pathlib import Path
from statistics import median, mean
from zipfile import ZipFile

from research.marathon_execution.bank import BASE, CORE, size_buy, size_sell
from research.sequence_retrain import data, run as harness


def bucket(tape, t):
    start=bisect_left(tape,(t,))
    stop=bisect_left(tape,(t+1,))
    return tape[start:stop]


def bracket(tape, entry_s, exit_s, p=BASE):
    if exit_s<=entry_s:
        raise ValueError('exit must be in a later second')
    e,x=bucket(tape,entry_s),bucket(tape,exit_s)
    if not e or not x:
        raise ValueError('cannot bound an unobserved quote')
    acquired=[size_buy(s,p.lot,p.venue,p.entry_net,p.slip) for s in e]
    # Exit credit is nondecreasing in token amount for any fixed snapshot.
    # This reduces a full Cartesian enumeration to O(n_entry+n_exit).
    lower=min(size_sell(s,min(acquired),p.venue,p.exit_net,p.slip) for s in x)-p.lot
    upper=max(size_sell(s,max(acquired),p.venue,p.exit_net,p.slip) for s in x)-p.lot
    first=size_sell(x[0],acquired[0],p.venue,p.exit_net,p.slip)-p.lot
    return lower,first,upper,len(e),len(x)


def stats(v):
    if not v: return dict(n=0)
    return dict(n=len(v),cost_pnl_floor_mean=mean(x[0] for x in v),
        first_snapshot_pnl_mean=mean(x[1] for x in v),cost_pnl_ceiling_mean=mean(x[2] for x in v),
        mean_width=mean(x[2]-x[0] for x in v),median_width=median(x[2]-x[0] for x in v),
        anytime_positive=sum(x[2]>0 for x in v),always_positive=sum(x[0]>0 for x in v),
        strict_sign_flip_possible=sum(x[0]<0<x[2] for x in v),
        positive_first_but_negative_in_band=sum(x[1]>0 and x[0]<0 for x in v),
        negative_first_but_positive_in_band=sum(x[1]<0 and x[2]>0 for x in v),
        entry_tie_n=sum(x[3]>1 for x in v),exit_tie_n=sum(x[4]>1 for x in v))


def audit(zip_path,corpus):
    if data.sha(zip_path)!=data.PIN or data.sha(corpus)!=CORE:
        raise ValueError('expected pinned archive and corpus')
    rr,rejects,_=harness.load_records(corpus)
    if rejects or len(rr)!=17805: raise ValueError('unexpected corpus rows')
    out={}
    with ZipFile(zip_path) as z:
        for phase in ('july','earlier','pump'):
            member,tapes,counts=data.read_member(z,phase)
            rows=[r for r in rr if r.source in (phase,member)]
            v=[]
            for r in rows:
                if r.status!='closed': continue
                q=bracket(tapes[r.mint],r.entry_time,r.exit_time)
                if abs(q[1]-r.net_return*BASE.lot)>1e-10:
                    raise ValueError('first variant does not reproduce original proxy')
                if q[0]>q[1] or q[1]>q[2]:
                    raise ValueError('first variant outside range')
                v.append(q)
            out[phase]=dict(status=dict(Counter(r.status for r in rows)),
                all_priced=stats(v),tied_priced_only=stats([x for x in v if x[3]>1 or x[4]>1]),
                uniquely_timed_priced=stats([x for x in v if x[3]==x[4]==1]))
            del tapes
    return dict(scope='archived virtual snapshots and first known fill seconds only',
                source_sha=data.PIN,corpus_sha=CORE,economic_qualified=False,cohorts=out)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('pinned_cented_archive',type=Path)
    parser.add_argument('pinned_corpus',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.pinned_cented_archive,args.pinned_corpus),indent=2,allow_nan=False))


if __name__=='__main__': main()
