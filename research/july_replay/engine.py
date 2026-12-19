"""Strict one-account entry replay. Proxy or synthetic evidence; never real execution."""
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json

from neural import buy, sell
from strategy import FEE, FIXED, SOL
from study_chordia import DRAWS, SEED, STAKE, START, delta_interval, ledger, np, strict_quote


@dataclass(frozen=True)
class Scenario:
    name: str
    entry_delay: int
    exit_delay: int
    network_sol_per_leg: float
    slippage_per_leg: float


BASE = Scenario('base', 2, 0, FIXED, .0025)
ADVERSE = Scenario('adverse', 3, 1, 2 * FIXED, .005)


@dataclass(frozen=True)
class Detail:
    status: str
    net: float | None = None
    entry: tuple | None = None
    exit: tuple | None = None
    qty: float | None = None


def price(tape, t, s):
    entry = strict_quote(tape, t+s.entry_delay, t+s.entry_delay+1)
    if entry is None:
        return Detail('no_entry')
    x = entry[4]
    y = x / entry[5]
    if s == BASE:
        qty = buy(STAKE, x, y)
    else:
        spend = (STAKE/SOL - s.network_sol_per_leg)/(1+FEE)
        qty = y * spend/(x+spend) * (1-s.slippage_per_leg)
    earliest = entry[0]+5+s.exit_delay
    out = strict_quote(tape, earliest, earliest+3)
    if out is None:
        return Detail('unknown_exit', entry=entry, qty=qty)
    x, y = out[4], out[4]/out[5]
    proceeds = (sell(qty, x, y) if s == BASE else
                max(0., (x*qty/(y+qty)*(1-FEE)*(1-s.slippage_per_leg) - s.network_sol_per_leg)*SOL))
    return Detail('priced', net=proceeds-STAKE, entry=entry, exit=out, qty=qty)


def roll(slots, get, full=False):
    a = ledger([(t, d.status, d.net) for t,m in slots for d in [get(t,m)]], capture_fates=full)
    a.pop('series')
    if a['priced']+a['unknown']+a['no_entry'] != a['attempts']:
        raise AssertionError('attempt funnel does not reconcile')
    if a['attempts']+a['unresolved_blocked']+a['cash_blocked'] != len(slots):
        raise AssertionError('opportunity funnel does not reconcile')
    a.update(buys=a['priced']+a['unknown'], free_cash_usd=a['stress_cash_usd'],
             final_equity_usd=None if a['unknown'] else a['stress_cash_usd'])
    return a


def digest(plan):
    return hashlib.sha256(json.dumps([(s.clock,s.candidate,s.alternatives,s.control) for s in plan],
        ensure_ascii=True,separators=(',',':')).encode()).hexdigest()


def blank_wait(n):
    return dict(decisions=n, attempts=0, buys=0, priced=0, unknown=0, known_pnl_usd=0.,
                free_cash_usd=START, unknown_locked_usd=0., final_equity_usd=START,
                stress_drawdown=0.)


def one_scenario(plan, tapes, scenario, draws=DRAWS):
    matched = [s for s in plan if s.control is not None]
    span = scenario.entry_delay + 1 + 5 + scenario.exit_delay + 3
    if any(b.clock-a.clock <= span for a,b in zip(matched, matched[1:])):
        raise ValueError('execution windows overlap on the archive clock')
    @lru_cache(maxsize=None)
    def get(t,m):
        return price(tapes[m],t,scenario)
    cand = [(s.clock,s.candidate) for s in matched]
    first = [(s.clock,s.control) for s in matched]
    candidate = roll(cand, get, True)
    random0 = roll(first,get,True)
    fates = (candidate.pop('slot_fates'), random0.pop('slot_fates'))
    keys = ('attempts','buys','priced','unknown','known_pnl_usd','free_cash_usd','stress_drawdown')
    paths = []
    rng = np.random.default_rng(SEED)
    for i in range(draws):
        picks = [(s.clock,s.alternatives[int(rng.integers(len(s.alternatives)))]) for s in matched]
        if i == 0 and picks != first:
            raise AssertionError('single trace deviates from first frozen matched random draw')
        acc = random0 if i == 0 else roll(picks,get)
        paths.append([acc[k] for k in keys])
    percentiles = (dict(zip(keys,np.quantile(paths,[.05,.5,.95],axis=0).T.tolist())) if paths else {})
    value = lambda t,m: (t,get(t,m).status,get(t,m).net)
    contrast = delta_interval([value(*a) for a in cand],
        [[value(s.clock,m) for m in s.alternatives] for s in matched])
    report = dict(assumptions=dict(start_usd=START, stake_usd=STAKE, max_open=1,
          fee_each_leg=FEE, historical_sol_usd_assumption=SOL,
          network_sol_each_leg=scenario.network_sol_per_leg, slippage_each_leg=scenario.slippage_per_leg,
          entry_window_s=[scenario.entry_delay, scenario.entry_delay+1],
          exit_window_from_entry_s=[5+scenario.exit_delay,8+scenario.exit_delay]),
        wait=blank_wait(len(matched)), candidate=candidate, random_first_path=random0,
        random_trials=draws, random_seed=SEED, random_p05_p50_p95=percentiles,
        independent_stress_difference_per_opportunity_block95=contrast)
    return report, fates, get


def run(plan, tapes, meta, synthetic=False, *, export=False, draws=DRAWS, chart_mint=None, chart_policy=None):
    if draws < 1:
        raise ValueError('at least one random draw required')
    if chart_mint and chart_mint not in tapes:
        raise ValueError('requested chart mint absent from input')
    matched = [s for s in plan if s.control is not None]
    out = dict(schema='meme.july-replay.v1', input='synthetic' if synthetic else 'reused_july',
         source=meta, schedule_source='hand-built fixture' if synthetic else 'historical OIBVOL rule',
         source_roles='archive signals are a proxy, not contemporaneous opportunities; stress drawdown is settlement-to-settlement, not intratrade',
         frozen_rule='Chordia OIBVOL > 0, completed archived five-second bars, ≥3 swaps',
         scheduled=len(plan), unmatched=len(plan)-len(matched), matched=len(matched),
         schedule_sha256=digest(plan),
         causal=dict(status='not_applicable_synthetic' if synthetic else 'unidentifiable',
            causal_opportunities=None, admitted_buys=0, pnl_estimate_usd=None,
            archive_proxy_is_not_the_bot_timeline=True,
            missing=['contemporaneous receipt', 'successful decode and proof-ready/handoff',
                     'revision ordering in bot clock', 'proven mint/venue and real capacity before each trade']),
         promote=False, scenarios={})
    events = []
    for scenario in (BASE, ADVERSE):
        stats,fates,get = one_scenario(plan,tapes,scenario,draws)
        out['scenarios'][scenario.name] = stats
        if export and scenario == BASE:
            events = make_events(matched, tapes, fates, get, synthetic, chart_mint, chart_policy)
    return out, events


def make_events(matched, tapes, fates, get, synthetic, chart_mint, chart_policy):
    rows = []
    for s, cf, rf in zip(matched,*fates,strict=True):
        t = s.clock
        if cf[0] != t or rf[0] != t:
            raise ValueError('fate alignment mismatch')
        for policy,m,fate in [('candidate',s.candidate,cf[1]),('random',s.control,rf[1]),
                              ('wait',s.candidate,'wait')]:
            if (chart_policy and policy != chart_policy) or (chart_mint and m != chart_mint):
                continue
            oid = f'{policy}/{m}/{t}'
            seq = 0
            def emit(kind,time,reason,role,value=None,effective=None):
                nonlocal seq
                seq += 1
                r = dict(schema='meme.replay-event.v1',opportunity_id=oid,event_id=f'{oid}/{seq}',
                    mint=m,policy=policy,kind=kind,reason=reason,time_s=time,time_role=role,
                    source_clock='synthetic_s' if synthetic else 'archive_event_s',
                    value=value,unit='SOL/token' if value is not None else None,
                    tier='synthetic' if synthetic else 'archive_proxy')
                if effective is not None:
                    r.update(effective_value=effective,effective_unit='SOL/token')
                rows.append(r)
            admitted = fate in ('priced','no_entry','unknown_exit')
            emit('decision',t,'attempt' if admitted else fate,'modeled_decision_clock')
            # Keep each source trade in the episode (including tied-second rows); stable
            # file order is not local causal order. Do not select/smooth rows by outcome.
            tape = tapes[m]
            start = bisect_left(tape,(t-5,))
            end = bisect_left(tape,(t+12,))
            for r in tape[start:end]:
                emit('quote',r[0],'marginal_observation','source_event',r[5])
            if not admitted:
                continue
            d = get(t,m)
            if fate != d.status:
                raise ValueError('account fate differs from quote model')
            if d.entry is None:
                emit('timeout',t+3,'entry_window_closed_no_observation','modeled_deadline')
                continue
            emit('buy',d.entry[0],'modeled_entry','source_event',d.entry[5],STAKE/SOL/d.qty)
            if d.exit is None:
                emit('unknown',d.entry[0]+8,'exit_window_ended_no_price_lot_still_locked','modeled_deadline')
            else:
                emit('sell',d.exit[0],'modeled_exit','source_event',d.exit[5],(STAKE+d.net)/SOL/d.qty)
    # Sorting equal timestamps stabilizes JSON only; there is no sub-second order claim.
    return sorted(rows,key=lambda r:(r['time_s'],r['opportunity_id'],int(r['event_id'].rsplit('/',1)[1])))
