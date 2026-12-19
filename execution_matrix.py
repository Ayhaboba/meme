"""Frozen sensitivity test of paper execution on the Cented-Mint curve archive."""
from dataclasses import asdict, dataclass
import argparse
from bisect import bisect_left
import json
from hashlib import sha256
from pathlib import Path

from strategy import FEE, FIXED, SIZE, SOL
from walk_forward import (FILES, GRACE, HOLD, LABEL_SPAN, THRESHOLDS, first_signal,
                          fit, measure, np, predict, read_book, utc)

VENUE = 'pumpfun-sol-curve'
ARCHIVE_SHA256 = '3732459dda85e3ecc78f69894043f1779290b1a64b93148f0fb588eb3668d1c9'
BLOCK_SECONDS = 900


@dataclass(frozen=True)
class Scenario:
    name: str
    entry_delay: int
    entry_grace: int
    exit_delay: int
    venue_fee: float
    network_sol_per_leg: float
    slippage_per_leg: float

    @property
    def max_span(self):
        return self.entry_delay + self.entry_grace + HOLD + self.exit_delay + GRACE


# Fixed counterfactual assumptions, not estimated marginals or quantiles.
SCENARIOS = (
    Scenario('low', 1, 0, 0, FEE, .00004, .0010),
    Scenario('base', 2, 0, 0, FEE, FIXED, .0025),
    Scenario('adverse', 3, 0, 1, FEE, .00026, .0050),
)


def verify_source(path, venue=VENUE):
    if venue != VENUE:
        raise ValueError('unsupported research venue; PumpSwap requires a separate tape and calculator')
    h=sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024),b''):
            h.update(chunk)
    if h.hexdigest() != ARCHIVE_SHA256:
        raise ValueError('archive not the pinned calibration source; validate it as a new study first')


def outcome(tape, signal, scenario):
    due=signal+scenario.entry_delay
    i=bisect_left(tape,(due,))
    if i == len(tape) or tape[i][0] > due+scenario.entry_grace:
        return 'no_entry', 0.
    entry=tape[i]
    target=entry[0]+HOLD+scenario.exit_delay
    j=bisect_left(tape,(target,))
    if j == len(tape) or tape[j][0] > target+GRACE:
        return 'unknown_exit', -SIZE
    out=tape[j]
    fee,network,slippage=(scenario.venue_fee,scenario.network_sol_per_leg,scenario.slippage_per_leg)
    spend=(SIZE/SOL-network)/(1+fee)
    qty=entry[4]/entry[5]*spend/(entry[4]+spend)*(1-slippage)
    proceeds=out[4]*qty/(out[4]/out[5]+qty)*(1-fee)*(1-slippage)
    return 'priced', max(0,(proceeds-network)*SOL)-SIZE


def select_tapes(books):
    stages=[]; seen=set(); prior_end=None
    common_purge=max(s.max_span for s in SCENARIOS)
    for name in FILES:
        start,end,count,tapes=books[name]
        if prior_end is not None and start < prior_end:
            raise ValueError('archives overlap in clock time')
        opportunities=[]
        tail_censored=0
        for mint,tape in tapes.items():
            if mint in seen:
                continue
            signal=first_signal(tape,start,end,common_purge-LABEL_SPAN)
            if signal is not None:
                opportunities.append((mint,*signal,tape))
            elif first_signal(tape,start,end+common_purge,common_purge-LABEL_SPAN) is not None:
                tail_censored+=1
        opportunities.sort(key=lambda row:(row[1],row[0]))
        if not opportunities:
            raise ValueError('empty cohort after overlap and boundary exclusion')
        stages.append((opportunities,dict(file=name,raw_rows=count,mints=len(tapes),
            excluded_repeated_mints=len(seen.intersection(tapes)),from_utc=utc(start),
            through_exclusive_utc=utc(end),opportunities=len(opportunities),
            tail_censored_mints=tail_censored,
            no_setup_or_warmup_mints=len(tapes)-len(seen.intersection(tapes))-len(opportunities)-tail_censored)))
        seen.update(tapes)
        prior_end=end
    return stages


def label(rows, scenario):
    return [(mint,t,x,*outcome(tape,t,scenario)) for mint,t,x,tape in rows]


def block_interval(rows, mask, *, reps=4000):
    """Resample 15-minute blocks of paired stress-P&L vs WAIT, exploratory."""
    blocks={}
    for row,use in zip(rows,mask,strict=True):
        t=row[1]//BLOCK_SECONDS
        block=blocks.setdefault(t,[0,0.])
        block[0]+=1
        block[1]+=row[-1] if use else 0.
    if len(blocks)<2:
        return dict(blocks=len(blocks),low=None,high=None)
    arr=np.array([v for _,v in sorted(blocks.items())])
    rng=np.random.default_rng(76310)
    sampled=arr[rng.integers(len(arr),size=(reps,len(arr)))]
    means=sampled[:,:,1].sum(1)/sampled[:,:,0].sum(1)
    lo,hi=np.quantile(means,[.025,.975])
    return dict(blocks=len(blocks),low=float(lo),high=float(hi))


def report(rows, mask):
    result=measure(rows,mask)
    result['no_signal']=len(rows)-result['attempts']
    result['attempt_share']=result['attempts']/len(rows)
    result['fill_share_of_attempts']=result['fills']/result['attempts'] if result['attempts'] else None
    result['priced_share_of_fills']=result['priced']/result['fills'] if result['fills'] else None
    result['unknown_share_of_fills']=result['unknown']/result['fills'] if result['fills'] else None
    result['stress_usd_per_opportunity_interval']=block_interval(rows,mask)
    return result


def evaluate(books):
    stages=select_tapes(books)
    train,valid,test=[rows for rows,_ in stages]
    base=next(s for s in SCENARIOS if s.name=='base')
    base_valid=label(valid,base)
    base_test=label(test,base)
    model=fit(label(train,base))
    valid_scores=predict(model,base_valid)
    test_scores=predict(model,base_test)
    trials={h:measure(base_valid,valid_scores>h) for h in THRESHOLDS}
    pick=max(THRESHOLDS,key=lambda h:(trials[h]['stress_pnl_usd'],h))
    chosen=pick if trials[pick]['stress_pnl_usd']>0 else None
    none=np.zeros(len(test),dtype=bool)
    all_=np.ones(len(test),dtype=bool)
    frozen=test_scores>chosen if chosen is not None else none
    matrix={}
    for scenario in SCENARIOS:
        rows=label(test,scenario)
        matrix[scenario.name]={'assumptions':asdict(scenario),
            'wait':report(rows,none),
            'fixed_first_eligible':report(rows,all_),
            'ridge_positive_diagnostic_only':report(rows,test_scores>0.),
            'validation_frozen_policy':report(rows,frozen)}
    return dict(venue=VENUE,data_role='reused archived calibration, not fresh holdout',
        common_purge_seconds=max(s.max_span for s in SCENARIOS),
        cohorts={key:meta for key,(_,meta) in zip(('train','validation','test'),stages,strict=True)},
        frozen_policy='WAIT' if chosen is None else {'ridge_cutoff_usd':chosen},
        validation_base_thresholds=trials,test_matrix=matrix,
        units='Independent USD opportunities; no portfolio compounding and no live fills.',
        admission=dict(approved=False,reasons=['archive previously used','no prospective receive-time manifest',
             'no independent held-out day series'],pumpswap='observation only; separate tape and costs required'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path,help='pinned Cented-Mint archive')
    parser.add_argument('--venue',default=VENUE)
    args=parser.parse_args()
    try:
        verify_source(args.archive,args.venue)
        result=evaluate(read_book(args.archive))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
