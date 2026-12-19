"""Frozen execution-feasibility proxies on fixed archived signals; never live orders."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import expm1
from pathlib import Path
from statistics import median, mean
from zipfile import ZipFile
import random

from research.sequence_retrain import data, run as harness

HERE = Path(__file__).parent
PROTOCOL_SHA = '8b81f2f85469f51acda307afa0171e77c2f1c555cba9d0484b1651fe80058fe3'
CORE = '2b4f7522e4606383028043d0fa2a39936537489520312efcb0e145d46b8e5b2a'
SOL_USD = 57.75
EPS = 1e-10


@dataclass(frozen=True)
class Plan:
    lot: float = .75
    capital: float = 20.
    venue: float = .0125
    entry_net: float = .00013
    exit_net: float = .00013
    slip: float = .0025
    delay: int = 2
    entry_grace: int = 1
    hold: int = 5
    exit_grace: int = 3
    proof_lag: int = 0  # hypothetical added age; no receipt time
    entry_picker: str = 'forward'
    exit_picker: str = 'forward'
    ttl: int = 1
    min_prior_depth: float = 0.
    max_buy_spot_jump: float | None = None
    max_exit_spot_drop: float | None = None
    entry_impact_cap: float | None = None
    exit_impact_cap: float | None = None
    clock_anchor: str = 'from_fill'
    require_activity: int = 0
    require_preentry_freshness: bool = False
    fail_buy_fee: float = 0.
    fail_sell_fee: float = 0.
    extra_roundtrip_frac: float = 0.
    real_buffer_frac: float = 0.  # hypothetical tolerance, never actual reserves
    fixed_supply_assumption: bool = False  # demonstration-only spot ratio ignores curve impact
    arrival_spot_counterfactual: bool = False  # no viability inference
    positions: int = 1
    sticky_unknown: bool = True
    mark_unknown_frac: float = 0.  # stress never a quoted sale
    reset_daily: bool = False
    skip_hour_start: int = 0
    forbid_simultaneous_signals: bool = False


BASE = Plan()


@dataclass(frozen=True)
class Outcome:
    status: str
    earliest: int
    buy: int | None = None
    sell: int | None = None
    credit: float = 0.
    debit_other: float = 0.
    gross: float | None = None  # size impact, no venue/network/slippage
    mark: float | None = None  # marginal benchmark ignoring own impact
    need_move: float | None = None
    pre_d: float | None = None
    reason: str = ''


@dataclass(frozen=True)
class Trial:
    slug: str
    mechanism: str
    family: str
    claim: str
    plan: Plan
    criterion: str = 'acct'
    kind: str = 'hypothesis'


def v(slug,mechanism,family,claim,crit='acct',kind='hypothesis',**changes):
    return Trial(slug,mechanism,family,claim,replace(BASE,**changes),crit,kind)


# Fixed before any outputs. Same-mechanism knobs retain mechanism IDs.
TRIALS = [
    v('baseline','reference','ledger','The unmodified proxy reference is nonnegative.'),
    v('venue-free','venue-fee','fee','Removing venue fee alone closes the feasibility gap.',venue=0.),
    v('venue-half','venue-fee','fee','Halving venue fee alone suffices.',kind='parameter_variant',venue=.00625),
    v('network-free','network-fee','fee','Removing base and priority network charge alone suffices.',entry_net=0.,exit_net=0.),
    v('network-minimum','network-fee','fee','5k lamport/leg sensitivity suffices.',kind='parameter_variant',entry_net=.000005,exit_net=.000005),
    v('network-observed-p50','network-fee','fee','The measured different-venue 28,952-lamport context suffices.',kind='parameter_variant',entry_net=.000028952,exit_net=.000028952),
    v('network-observed-p90','network-fee','fee','The measured different-venue 154,600-lamport stress suffices.',kind='parameter_variant',entry_net=.0001546,exit_net=.0001546),
    v('no-slippage','additional-price-slippage','fee','Removing extra price slippage alone suffices.',slip=0.),
    v('asymmetric-network','asymmetric-network','fee','Reducing only entry priority spend is enough.',entry_net=.000005),
    v('no-costs','upper-bound-cost','fee','No execution expense other than size impact makes priced mean positive.',crit='mean',entry_net=0.,exit_net=0.,venue=0.,slip=0.),
    v('small-lot','lot-scale','capacity','A smaller .25 lot lifts the fixed signal economic account.',lot=.25),
    v('large-lot','lot-scale','capacity','A $2 lot lifts the fixed signal economic account.',kind='parameter_variant',lot=2.),
    v('twenty-lot','lot-scale','capacity','A $5 lot lifts the fixed signal economic account.',kind='parameter_variant',lot=5.),
    v('capital','balance-scale','capital','With $100 cash, the fixed $.75 policy is not loss-making.',capital=100.),
    v('buy-cap','buy-size-impact-cap','capacity','Guarding entry size impact alone suffices.',entry_impact_cap=.001),
    v('sell-cap','sell-size-impact-cap','capacity','Guarding exit size impact alone suffices.',exit_impact_cap=.001),
    v('buffer','virtual-redeemable-buffer','capacity','Taking at most .05% of virtual liquid reserves suffices (hypothetical buffer).',real_buffer_frac=.0005),
    v('deep','prior-depth','capacity','Demand at least 45 virtual SOL at last prior quote.',min_prior_depth=45.),
    v('busy-market','prior-cadence','capacity','Demand eight swaps across the previous four seconds.',require_activity=8),
    v('moving-quote-buy','entry-quote-drift','drift','Veto buying if current quote rose more than 1% vs last prior.',max_buy_spot_jump=.01),
    v('moving-quote-exit','exit-floor','drift','Do not sell below a 4% marginal price drop (unknown stays locked).',max_exit_spot_drop=.04),
    v('literal-no-drift-cost','zero-drift-roundtrip','drift','A stationary marginal price is enough to beat base fees.',crit='mean',fixed_supply_assumption=True),
    v('book-idea','benchmark-price','drift','Using marginal price instead of sized quote would lift priced average.',crit='mean',arrival_spot_counterfactual=True),
    v('entry-pre-state','snapshot-before-event','quote','Using the preceding state on both legs instead of same archived tick suffices.',entry_picker='prior',exit_picker='prior'),
    v('distinct-seconds','timestamp-tie-veto','quote','Only unique-second prints can support a feasible account.',entry_picker='unique',exit_picker='unique'),
    v('first-after','strict-next-second','quote','Moving both inclusive-ready boundaries forward one second suffices.',entry_picker='strict',exit_picker='strict'),
    v('quote-asof','asof-quote-not-future','quote','Last strictly preceding snapshot no older than 1s suffices.',entry_picker='asof',exit_picker='asof'),
    v('fresh-predecision','visibility-freshness','quote','Require no more than a one-second wait since last predecision snapshot.',require_preentry_freshness=True),
    v('entry-fast','modeled-latency','clock','A hypothetical one-second submission delay suffices.',delay=1),
    v('entry-slower','modeled-latency','clock','A hypothetical three-second submission delay suffices.',kind='parameter_variant',delay=3),
    v('entry-slowest','modeled-latency','clock','A hypothetical ten-second submission delay suffices.',kind='parameter_variant',delay=10),
    v('proof-2','proof-availability','clock','Add two seconds to quote proof on each leg; no access-time claim.',proof_lag=2),
    v('entry-window','entry-deadline','clock','A 3s entry window rather than 1s can salvage outcomes.',entry_grace=3),
    v('exit-window','exit-deadline','clock','An 8s exit window rather than 3s can salvage outcomes.',exit_grace=8),
    v('hold-after-decision','inventory-hold-anchor','clock','Set exit horizon relative to decision rather than buy.',clock_anchor='from_signal'),
    v('long-hold','inventory-hold-duration','clock','A 12-second fixed hold compensates expenses.',hold=12),
    v('failed-buy','attempt-fee-buy','fee','Even charging network fees on each failed attempt remains feasible.',fail_buy_fee=.00013*SOL_USD),
    v('failed-exit','attempt-fee-sell','fee','Charging one failed close attempt fee does not materially worsen terminal value.',crit='no_recovery_value',fail_sell_fee=.00013*SOL_USD),
    v('stress-add','adverse-gap-stress','ledger','Adding 2pp sizing/execution uncertainty preserves nonnegative cash.',extra_roundtrip_frac=.02),
    v('resolve-zero','loss-at-deadline','ledger','Releasing a risk slot only after stress write-off improves usable cash.',sticky_unknown=False),
    v('resolve-half','zero-recovery-sensitivity','ledger','Even a hypothetical 50% recovery mark rescues value without pretending to exit.',crit='no_recovery_value',mark_unknown_frac=.5),
    v('two-positions','concurrent-position-cap','ledger','Two risk slots instead of one rescue feasibility.',positions=2),
    v('five-positions','concurrent-position-cap','ledger','Five risk slots instead of one rescue feasibility.',kind='parameter_variant',positions=5),
    v('new-day','utc-boundary-capital-reset','ledger','Separate day cohorts remain nonnegative when not pooled with earlier days.',reset_daily=True),
    v('avoid-burst','same-second-budget-conflict','ledger','Skip multi-signal seconds to avoid ambiguous resource sequencing.',forbid_simultaneous_signals=True),
    v('cooldown','hour-start-quiet','ledger','Quarantine first 5 minutes of each hour; remaining flow covers expenses.',skip_hour_start=300),
]


def prior(tape, t):
    ix=bisect_left(tape,(t,))-1
    return tape[ix] if ix >= 0 else None


def choose(tape, a, b, mode, ttl):
    """Return execution timestamp and archived reserve row; b inclusive."""
    if a>b:
        return None
    if mode=='asof':
        q=prior(tape,a)
        return (a,q) if q is not None and a-q[0]<=ttl else None
    i=bisect_left(tape,(a+int(mode=='strict'),))
    while i<len(tape):
        q=tape[i]
        t=q[0]
        if t>b:
            return None
        if mode=='prior':
            return (t,tape[i-1]) if i>0 else None
        if mode=='unique' and ((i>0 and tape[i-1][0]==t) or (i+1<len(tape) and tape[i+1][0]==t)):
            i+=1
            continue
        return t,q
    return None


def size_buy(q, lot, venue, net, slip):
    x,y=q[4],q[4]/q[5]
    s=(lot/SOL_USD-net)/(1+venue)
    return y*s/(x+s)*(1-slip) if s>0 else 0.


def size_sell(q, tokens, venue, net, slip):
    x,y=q[4],q[4]/q[5]
    return max(0.,(x*tokens/(y+tokens)*(1-venue)*(1-slip)-net)*SOL_USD)


def simulate(tape,r,p):
    t=r.decision_time
    d=prior(tape,t)
    depth=d[4] if d else None
    done=t+p.delay+p.entry_grace
    def no(reason,cost=0.):
        return Outcome('no_fill',done,debit_other=cost,pre_d=depth,reason=reason)
    if p.min_prior_depth and (depth is None or depth<p.min_prior_depth):
        return no('prior-depth')
    if p.require_preentry_freshness and (d is None or t-d[0]>p.ttl):
        return no('prior-stale')
    if p.require_activity:
        count=bisect_left(tape,(t,))-bisect_left(tape,(t-4,))
        if count<p.require_activity:
            return no('prior-activity')
    entry=choose(tape,t+p.delay+p.proof_lag,done,p.entry_picker,p.ttl)
    if not entry:
        return no('late-or-missing-entry',p.fail_buy_fee)
    bt,e=entry
    if p.max_buy_spot_jump is not None and (d is None or e[5]/d[5]-1>p.max_buy_spot_jump):
        return no('entry-slippage-veto')
    s=p.lot/SOL_USD
    impact=s/(e[4]+s)
    if p.entry_impact_cap is not None and impact>p.entry_impact_cap:
        return no('entry-impact')
    if p.real_buffer_frac and s>e[4]*p.real_buffer_frac:
        return no('virtual-buffer-entry')
    n=size_buy(e,p.lot,p.venue,p.entry_net,p.slip)
    if n<=0:
        return no('unaffordable-fee',p.fail_buy_fee)
    anchor=bt if p.clock_anchor=='from_fill' else t
    close=max(anchor+p.hold,bt+1)
    finish=close+p.exit_grace
    def unknown(reason):
        return Outcome('unknown',finish,buy=bt,debit_other=p.fail_sell_fee,pre_d=depth,reason=reason)
    xt=choose(tape,close+p.proof_lag,finish,p.exit_picker,p.ttl)
    if not xt:
        return unknown('late-or-missing-exit')
    et,x=xt
    if p.max_exit_spot_drop is not None and x[5]/e[5]-1 < -p.max_exit_spot_drop:
        return unknown('exit-floor-veto')
    sy=x[4]/x[5]
    if p.exit_impact_cap is not None and n/(sy+n)>p.exit_impact_cap:
        return unknown('exit-impact')
    if p.real_buffer_frac and (x[4]*n/(sy+n))>x[4]*p.real_buffer_frac:
        return unknown('virtual-buffer-exit')
    market_mark=p.lot*(x[5]/e[5]-1)
    token0=size_buy(e,p.lot,0.,0.,0.)
    gross=size_sell(x,token0,0.,0.,0.)-p.lot
    c=size_sell(x,n,p.venue,p.exit_net,p.slip)
    need_denom=x[4]*n*(1-p.venue)*(1-p.slip)/(p.lot/SOL_USD+p.exit_net)-n
    required=x[4]/need_denom/e[5]-1 if need_denom>0 else None
    if p.fixed_supply_assumption:
        # Same marginal mark, same observed exit x, retaining both modeled cost layers.
        flat=list(x); flat[5]=e[5]
        c=size_sell(flat,n,p.venue,p.exit_net,p.slip)
    if p.arrival_spot_counterfactual:
        # A display-only moment-to-moment benchmark, not an available execution.
        c=p.lot+market_mark
    return Outcome('closed',et,buy=bt,sell=et,credit=max(0.,c-p.lot*p.extra_roundtrip_frac),
        gross=gross,mark=market_mark,need_move=required,pre_d=depth)


def book(rows_data,selected,p):
    cash=p.capital
    max_cash=cash
    drawdown=0.
    realized=other=stress_recovery=0.
    pending=[]
    c=Counter(signals=len(selected),attempts=0,buys=0,priced=0,unknown=0,no_fill=0,busy=0,policy_skipped=0,insufficient=0)
    priced_pnls=[]
    def settle(when):
        nonlocal pending,cash,realized,mark,stress_recovery,other,max_cash,drawdown
        keep=[]
        for o in pending:
            if o.earliest>=when or (o.status=='unknown' and p.sticky_unknown):
                keep.append(o)
            elif o.status=='closed':
                cash+=o.credit
                realised=o.credit-p.lot
                realized+=realised
                priced_pnls.append(realised)
                c['priced']+=1
            elif o.status=='unknown':
                # Loss assumed already paid on buy; release slot, not a quoted sale.
                hypothetical=p.lot*p.mark_unknown_frac
                cash+=hypothetical
                stress_recovery+=hypothetical
        pending=keep
        max_cash=max(max_cash,cash)
        drawdown=max(drawdown,(max_cash-cash)/max_cash)
    same=Counter(r.decision_time for r,_ in rows_data if r.id in selected)
    for r,o in rows_data:
        t=r.decision_time
        settle(t)
        if r.id not in selected: continue
        if (p.skip_hour_start and t%3600 < p.skip_hour_start) or (p.forbid_simultaneous_signals and same[t]>1):
            c['policy_skipped']+=1
            continue
        if len(pending)>=p.positions:
            c['busy']+=1
            continue
        if cash+EPS < p.lot+o.debit_other:
            c['insufficient']+=1
            continue
        c['attempts']+=1
        pending.append(o)
        cash-=o.debit_other
        other+=o.debit_other
        if o.status=='no_fill':
            c['no_fill']+=1
        else:
            c['buys']+=1
            cash-=p.lot
            if o.status=='unknown': c['unknown']+=1
        max_cash=max(max_cash,cash)
        drawdown=max(drawdown,(max_cash-cash)/max_cash)
    settle(float('inf'))
    locked=sum(p.lot for o in pending if o.status=='unknown')
    mark=locked*p.mark_unknown_frac
    return dict(counts=dict(c),free_usd=cash,marked_proxy_usd=cash+mark,
        initial_usd=p.capital, realized_priced_pnl_usd=realized, paid_other_usd=other,
        locked_usd=locked, assumed_recovery_usd=mark+stress_recovery,
        free_without_top_priced_contribution_usd=cash-max([0.,*priced_pnls]),
        peak_free_cash_drawdown=drawdown)


def picked(r):
    return int.from_bytes(sha256(('execution-v1:'+r.id).encode()).digest()[:8],'big')%4==0


def key(r,o):
    depth=o.pre_d
    d=0 if depth is None else 1 if depth<33 else 2 if depth<45 else 3
    n=sum(expm1(q[0]) for q in r.steps)
    a=1 if n<8 else 2 if n<20 else 3 if n<50 else 4
    return (r.decision_time//3600,d,a)


def matched(selected, rs, plan, n=100):
    rng=random.Random(30191)
    groups=defaultdict(list)
    k=Counter()
    for r,o in rs:
        h=key(r,o)
        groups[h].append(r.id)
        if r.id in selected: k[h]+=1
    alternatives=sum(len(groups[h])-n for h,n in k.items())
    by_id={r.id:(r,o) for r,o in rs}
    vals=[]
    for _ in range(n):
        s=set().union(*(rng.sample(groups[h],q) for h,q in sorted(k.items())))
        rr=sorted((by_id[i] for i in s),key=lambda q:(q[0].decision_time,q[0].id))
        vals.append(book(rr,s,plan)['free_usd'])
    return dict(paths=n,alternatives=alternatives,free_min=min(vals),free_median=median(vals),free_max=max(vals))


def cond(seq):
    return float(mean(seq)) if seq else None


def overview(ro):
    nn=Counter(o.status for _,o in ro)
    pairs=[o for _,o in ro if o.status=='closed']
    return dict(opportunities=len(ro),closed_n=len(pairs),no_fill_n=nn['no_fill'],unknown_n=nn['unknown'],
        gross_per_priced=cond([o.gross for o in pairs]),mark_per_priced=cond([o.mark for o in pairs]),
        median_required_marginal_drift=median(q) if (q:=[o.need_move for o in pairs if o.need_move is not None]) else None,
        reasons=dict(Counter(o.reason for _,o in ro if o.reason)))


def execute(rows,tapes,trial):
    p=trial.plan
    ro=[(r,simulate(tapes[r.mint],r,p)) for r in rows]
    selected={r.id for r in rows if picked(r)}
    ledger=book(ro,selected,p)
    daily={}
    if p.reset_daily:
        for day in sorted({r.day for r in rows}):
            rr=[(r,o) for r,o in ro if r.day==day]
            ss=selected & {r.id for r,_ in rr}
            daily[str(day)]=book(rr,ss,p)
    randomr=matched(selected,ro,p)
    out=overview(ro)
    priced=[o.credit-p.lot for _,o in ro if o.status=='closed']
    out.update(ledger=ledger,random=randomr,
        net_per_priced=cond(priced), gross_to_net_drag=out['gross_per_priced']-mean(priced) if priced else None,
        priced_wins=sum(n>0 for n in priced), cohort_days=len({r.day for r in rows}),daily=daily)
    out['candidate_support']=(out['closed_n']>=200 and out['closed_n']>=.1*len(rows))
    sel_up=ledger['free_usd']>p.capital+EPS and ledger['free_usd']>randomr['free_median']+EPS
    if trial.criterion=='mean':
        out['pass_proxy']=(out['candidate_support'] and out['net_per_priced']>0)
    elif trial.criterion=='no_recovery_value':
        out['pass_proxy']=(out['candidate_support'] and ledger['marked_proxy_usd']>p.capital+EPS)
    elif p.reset_daily:
        out['pass_proxy']=(out['candidate_support'] and bool(daily) and all(v['free_usd']>=p.capital for v in daily.values()) and sel_up)
    else:
        out['pass_proxy']=(out['candidate_support'] and sel_up and randomr['alternatives']>0
                           and ledger['free_without_top_priced_contribution_usd']>=p.capital-EPS)
    return out


def digest(buf):
    return sha256(json.dumps(buf,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def event(item,status,source,at,out=None):
    dst=dict(author='execution',experiment_id='EXEC-'+item.slug,mechanism_id='EXEC-'+item.mechanism,
        family=item.family,kind=item.kind,status=status,timestamp=at,source_sha=source,priced_n=0,
        matched_strict=False,reason='frozen' if status=='planned' else 'archive-clock-unproved')
    if out is not None:
        dst.update(score_sha=digest(out),priced_n=out['pump']['closed_n'],outcome_sha=digest({k:v['ledger'] for k,v in out.items()}))
    return dst


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('pinned_cented_archive',type=Path)
    parser.add_argument('pinned_corpus',type=Path)
    parser.add_argument('output_prefix',type=Path)
    args=parser.parse_args()
    protocol=(HERE/'protocol.json').read_bytes()
    if sha256(protocol).hexdigest()!=PROTOCOL_SHA: raise ValueError('prereg changed')
    source=data.sha(args.pinned_cented_archive)
    if source!=data.PIN or data.sha(args.pinned_corpus)!=CORE: raise ValueError('not pinned reusable inputs')
    rows,dropped,d=harness.load_records(args.pinned_corpus)
    if d!=CORE or dropped or len(rows)!=17805: raise ValueError('pinned rows changed')
    terminal=args.output_prefix.with_suffix('.events.jsonl')
    aggregate=args.output_prefix.with_suffix('.aggregates.json')
    if terminal.exists() or aggregate.exists(): raise ValueError('refuse to overwrite')
    ts=lambda:datetime.now(timezone.utc).isoformat()
    out={x.slug:{} for x in TRIALS}
    with terminal.open('x') as ev, ZipFile(args.pinned_cented_archive) as z:
        def line(o):
            print(json.dumps(o,separators=(',',':')),file=ev,flush=True)
        for q in TRIALS: line(event(q,'planned',source,ts()))
        for phase in ('july','earlier','pump'):
            member,tapes,counts=data.read_member(z,phase)
            rr=[r for r in rows if r.source in (phase,member)]
            if len(rr)!=dict(july=8160,earlier=6310,pump=3335)[phase]:
                raise ValueError((member,len(rr)))
            for r in rr:  # reference implementation must reproduce every status and quote
                o=simulate(tapes[r.mint],r,BASE)
                if (r.status,r.entry_time,r.exit_time)!=(o.status,o.buy,o.sell):
                    raise ValueError('reference status or quote mismatch')
                if r.net_return is not None and abs((o.credit/BASE.lot-1)-r.net_return)>1e-10:
                    raise ValueError('reference cash mismatch')
            for variant in TRIALS:
                out[variant.slug][phase]=execute(rr,tapes,variant)
                if phase=='pump':
                    line(event(variant,'scored',source,ts(),out[variant.slug]))
            del tapes
    final={q.slug:dict(mechanism=q.mechanism,family=q.family,kind=q.kind,claim=q.claim,
        criterion=q.criterion,execution=q.plan.__dict__,cohorts=out[q.slug]) for q in TRIALS}
    with aggregate.open('x') as f:
        json.dump({'source_sha':source,'protocol_sha':PROTOCOL_SHA,'spec_count':len(TRIALS),
            'mechanisms':len({q.mechanism for q in TRIALS}), 'new_hypotheses':sum(q.kind=='hypothesis' for q in TRIALS),
            'economic_qualified':False,'rows':final},f,indent=2,allow_nan=False)
    print(f'{len(TRIALS)} scored specs; {sum(q.kind=="hypothesis" for q in TRIALS)} mechanisms; proxy only')


if __name__=='__main__': main()
