"""Static attribution on identical outer archived fill snapshots; not a replay."""
from bisect import bisect_left
import argparse
import json
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from research.qrf_entry.run import PREREG
from research.sequence_retrain import data, run as harness


def no_cost_pnl(entry, out, *, principal, sol_usd):
    sx, sy = entry[4], entry[4]/entry[5]
    ox, oy = out[4], out[4]/out[5]
    q = principal/sol_usd
    amount = sy*q/(sx+q)
    credit = sol_usd*ox*amount/(oy+amount)
    return credit-principal


def attribution(zip_path, corpus):
    if data.sha(zip_path)!=data.PIN:
        raise ValueError('non-pinned archive')
    p=json.loads(PREREG.read_text())
    rows,_,digest=harness.load_records(corpus)
    if digest!=p['core_sha256']:
        raise ValueError('need pinned core corpus')
    with ZipFile(zip_path) as z:
        _,tapes,_=data.read_member(z,'pump')
    net,gross,mark=[],[],[]
    for r in rows:
        if r.decision_time < p['test_start'] or r.status!='closed':
            continue
        tape=tapes[r.mint]
        e=tape[bisect_left(tape,(r.entry_time,))]
        s=tape[bisect_left(tape,(r.exit_time,))]
        if (e[0],s[0])!=(r.entry_time,r.exit_time):
            raise ValueError('fill evidence mismatch')
        check=data.outcome(tape,r.decision_time)
        if (check['entry_time'],check['exit_time'],check['net_return']) != (r.entry_time,r.exit_time,r.net_return):
            raise ValueError('recomputed original prices differ')
        net.append(r.net_return*harness.LOT_USD)
        gross.append(no_cost_pnl(e,s,principal=harness.LOT_USD,sol_usd=data.EXEC['sol_usd']))
        mark.append((s[5]/e[5]-1)*harness.LOT_USD)
    return {'paired_priced_rows':len(net),
        'mean_marginal_gross_usd_ignoring_own_impact':mean(mark),
        'mean_gross_usd_with_own_impact':mean(gross),
        'mean_net_usd_after_scenario_costs':mean(net),
        'mean_cost_drag_usd':mean(g-n for g,n in zip(gross,net,strict=True)),
        'mean_own_impact_usd':mean(m-g for m,g in zip(mark,gross,strict=True)),
        'positive_gross':sum(g>0 for g in gross),'positive_net':sum(n>0 for n in net),
        'basis':'same archived entry/exit ticks only; excludes unknown/no-entry and never a portfolio result'}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pinned_cented_zip',type=Path)
    parser.add_argument('core_corpus',type=Path)
    args=parser.parse_args()
    print(json.dumps(attribution(args.pinned_cented_zip,args.core_corpus),indent=2,allow_nan=False))
