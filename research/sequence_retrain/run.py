"""Chronological research replay. Archive event time is not a live clock."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import median

import numpy as np


SEED = 2026
INITIAL_USD = 20.0
LOT_USD = .75
EPS = 1e-10
MODEL_GRID = ((0., .75), (0., .90), (.02, .75), (.02, .90), (.04, .75), (.04, .90))
STRESS_EXTRA_FRAC = .02  # scenario, not an observed quoted cost


def integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def utc_day(t):
    return t // 86400


def iso_time(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).isoformat()


def iso_day(t):
    return datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()


@dataclass(frozen=True)
class Row:
    id: str
    mint: str
    venue: str
    tier: str
    source: str
    decision_time: int
    steps: tuple
    step_times: tuple
    net_return: float | None
    exit_available: bool | None
    label_ready_time: int | None
    status: str
    entry_time: int | None
    exit_time: int | None
    deadline_time: int | None
    entry_extra_cost_usd: float
    no_fill_cost_usd: float
    depth_sol: float | None

    @classmethod
    def from_record(cls, a):
        ids = [a.get(k) for k in ('id', 'mint', 'venue', 'tier', 'source')]
        if any(not isinstance(x, str) or not x for x in ids):
            raise ValueError('missing identity/tier/source')
        t = a.get('decision_time')
        times = tuple(a.get('step_times', ()))
        if not integer(t) or not times or any(not integer(s) or s > t for s in times):
            raise ValueError('noncausal or empty input sequence')
        if list(times) != sorted(times):
            raise ValueError('nonmonotonic sequence')
        steps = tuple(tuple(x) for x in a.get('steps', ()))
        if not steps or len(times) != len(steps) or not steps[0]:
            raise ValueError('invalid step dimensions')
        if any(len(x) != len(steps[0]) or not all(numeric(v) for v in x) for x in steps):
            raise ValueError('nonfinite or ragged input')
        if a.get('tier') == 'archive_proxy':
            # Archive row at a decision-second tie must not become model input
            # even if it is merely the closing boundary of a safe prior bucket.
            n = sum(q<t for q in times)
            times, steps = times[:n], steps[:n]
        if not times or times[-1] >= t:
            raise ValueError('no strictly prior features')
        status = a.get('status')
        aliases = {'priced':'closed', 'bought_unknown':'unknown', 'unpriced':'unknown',
                   'unfilled':'no_fill', 'no_entry':'no_fill', 'unknown_exit':'unknown'}
        status = aliases.get(status, status)
        if status not in ('closed', 'unknown', 'no_fill'):
            raise ValueError(f'unsupported status {status!r}')
        net, avail = a.get('net_return'), a.get('exit_available')
        if avail is not None and type(avail) is not bool:
            raise ValueError('availability is not ternary')
        if (net is not None and (not numeric(net) or avail is not True)) or (status == 'closed') != (net is not None):
            raise ValueError('priced return and observed execution status inconsistent')
        if avail is True and status != 'closed':
            raise ValueError('positive availability without priced exit')
        if status == 'no_fill' and avail is not None:
            raise ValueError('no entry gives no conditional exit label')
        ready, buy, sell = (a.get(k) for k in ('label_ready_time', 'entry_time', 'exit_time'))
        deadline = a.get('deadline_time', a.get('deadline', ready))
        if any(v is not None and (not integer(v) or v < t) for v in (ready, buy, sell, deadline)):
            raise ValueError('outcome precedes decision')
        if status == 'no_fill' and (buy is not None or sell is not None):
            raise ValueError('no-fill row has a fill timestamp')
        if status in ('closed','unknown') and buy is None:
            raise ValueError('buy not timestamped')
        if sell is not None and (buy is None or sell < buy):
            raise ValueError('sell before buy')
        if status == 'closed' and (sell is None or ready is None or ready < sell):
            raise ValueError('missing execution/label time')
        if status != 'closed' and sell is not None:
            raise ValueError('unknown must not carry a sell execution')
        if avail is False and ready is None:
            raise ValueError('observed negative needs mature evidence')
        costs = [a.get(k, 0.) for k in ('entry_extra_cost_usd', 'no_fill_cost_usd')]
        if any(not numeric(v) or v < 0 for v in costs):
            raise ValueError('invalid extra costs')
        depth = a.get('depth_sol')
        if depth is not None and (not numeric(depth) or depth < 0):
            raise ValueError('invalid predecision depth')
        return cls(*ids, t, steps, times, net, avail, ready, status, buy, sell, deadline, *costs, depth)

    @property
    def day(self):
        return utc_day(self.decision_time)

    def matches(self):
        depth = self.depth_sol
        depth_bin = 'unknown' if depth is None else 'lt33' if depth < 33 else 'lt45' if depth < 45 else 'ge45'
        # Feeds supply log1p(trade count) as feature 0, all from before decision.
        activity = sum(math.expm1(max(0., min(10., row[0]))) for row in self.steps)
        activity_bin = 'lt8' if activity < 8 else 'lt20' if activity < 20 else 'lt50' if activity < 50 else 'ge50'
        return (self.tier, self.venue, self.decision_time // 3600, depth_bin, activity_bin)


def load_records(path, *, allowed_tier='archive_proxy'):
    path = Path(path)
    rows, seen, rejects, digest = [], {}, Counter(), sha256()
    with path.open('rb') as raw:
        for i, line in enumerate(raw, 1):
            digest.update(line)
            if not line.strip():
                continue
            try:
                a = json.loads(line)
                if a.get('tier') != allowed_tier:
                    rejects['other_tier'] += 1
                    continue
                r = Row.from_record(a)
            except (ValueError, KeyError, TypeError, AttributeError) as err:
                raise ValueError(f'corpus row {i}: {err}') from err
            if r.id in seen:
                if r != seen[r.id]:
                    raise ValueError(f'conflicting duplicate decision: line {i}')
                rejects['exact_duplicate'] += 1
                continue
            seen[r.id] = r
            rows.append(r)
    if not rows:
        raise ValueError('no usable corpus rows')
    rows.sort(key=lambda r: (r.decision_time, r.id))
    seen_mints, unique = set(), []
    for r in rows:
        if r.mint in seen_mints:
            rejects['later_opportunity_same_mint'] += 1
            continue
        seen_mints.add(r.mint)
        unique.append(r)
    return unique, dict(rejects), digest.hexdigest()


def chronological_split(rows, valid_start=None, test_start=None):
    """Use fixed chronological cutoffs; default: whole UTC dates."""
    days = sorted({r.day for r in rows})
    if (valid_start is None) != (test_start is None):
        raise ValueError('provide both boundaries together')
    if valid_start is None:
        if len(days) < 3:
            raise ValueError('need at least three dates for chronological train/valid/test')
        i = min(max(1, len(days)*3//5), len(days)-2)
        j = min(max(i+1, len(days)*4//5), len(days)-1)
        valid_start, test_start = days[i]*86400, days[j]*86400
    if not valid_start < test_start:
        raise ValueError('boundaries must be ordered')
    train, valid, test = [], [], []
    for r in rows:
        (train if r.decision_time < valid_start else valid if r.decision_time < test_start else test).append(r)
    if not train or not valid or not test:
        raise ValueError('a split is empty')
    return train, valid, test, valid_start, test_start


def confirmed_before(r, cutoff):
    return r.label_ready_time is not None and r.label_ready_time < cutoff


def features(r):
    s = np.asarray(r.steps[-32:], dtype=np.float64)
    return np.concatenate((s[-1], s.mean(0), s.std(0), s[-1] - s[0], [len(s)]))


class Baseline:
    """Fixed ridge for priced net return, L2 gradient logistic for observed exit."""
    def fit(self, train, cutoff):
        known = [r for r in train if confirmed_before(r, cutoff) and r.exit_available is not None]
        priced = [r for r in known if r.net_return is not None]
        if len(priced) < 2 or len({r.exit_available for r in known}) != 2:
            raise ValueError('not enough matured priced labels or both availability classes')
        feat = np.stack([features(r) for r in known])
        self.mean = feat.mean(0)
        self.scale = np.maximum(feat.std(0), 1e-8)
        x = self.design(known)
        y = np.asarray([float(r.exit_available) for r in known])
        reg = np.r_[0., np.full(x.shape[1]-1, 1.)]
        self.avail = np.zeros(x.shape[1])
        step = 1/(.25*np.linalg.norm(x, ord=2)**2/len(x)+.03+1e-8)
        for _ in range(300):
            p = 1/(1+np.exp(-np.clip(x@self.avail, -30, 30)))
            self.avail -= step*(x.T@(p-y)/len(x)+.03*reg*self.avail)
        xp = self.design(priced)
        yp = np.asarray([r.net_return for r in priced])
        # Ten effective feature-specific pseudo-observations; intercept not penalized.
        self.net = np.linalg.solve(xp.T@xp+10*np.diag(reg), xp.T@yp)
        return self

    def design(self, rows):
        x = np.stack([features(r) for r in rows])
        z = np.clip((x-self.mean)/self.scale, -10., 10.)
        return np.c_[np.ones(len(z)), z]

    def predict(self, rows):
        x = self.design(rows)
        return list(zip(x @ self.net, 1/(1+np.exp(-np.clip(x @ self.avail, -30., 30.)))))

    def save(self, path):
        Path(path).write_text(json.dumps({k:getattr(self,k).tolist() for k in ('mean','scale','net','avail')})+'\n')


def run_account(rows, selected, stress_extra_frac=0.):
    """Chronological one-position cash ledger; unknown purchase locks until end."""
    cash, max_cash, drawdown = INITIAL_USD, INITIAL_USD, 0.
    locked, known_pnl, charged = 0., 0., 0.
    counts = Counter(signals=len(selected), attempts=0, buys=0, priced_exits=0, unknown=0,
                     no_fill=0, busy=0, insufficient_cash=0)
    # pending = (release time, dollars returned, price pnl, position cost, status).
    pending = None
    trades = []
    def mark():
        nonlocal max_cash, drawdown
        max_cash = max(max_cash,cash)
        drawdown = max(drawdown,(max_cash-cash)/max_cash)
    def settle(when):
        nonlocal pending, cash, known_pnl, locked
        if pending and pending[0] < when:  # no same-second inferred order
            _, amount, pnl, is_position = pending
            cash += amount
            known_pnl += pnl
            if is_position:
                locked = 0.
                counts['priced_exits'] += 1
                trades.append(pnl)
            pending = None
            mark()
    for r in rows:
        settle(r.decision_time)
        if r.id not in selected:
            continue
        if pending or locked > 0.:
            counts['busy'] += 1
            continue
        if cash+EPS < LOT_USD+max(r.entry_extra_cost_usd, r.no_fill_cost_usd):
            counts['insufficient_cash'] += 1
            continue
        counts['attempts'] += 1
        if r.status == 'no_fill':
            cash -= r.no_fill_cost_usd
            charged += r.no_fill_cost_usd
            mark()
            counts['no_fill'] += 1
            if r.deadline_time is not None:
                pending = (r.deadline_time, 0., 0., False)
            else:
                pending = (float('inf'),0.,0.,False)
            continue
        counts['buys'] += 1
        # The clean return for closed fills already includes both legs of base costs.
        # Entry costs, when separately evidenced, are debited now and netted from credit.
        cash -= LOT_USD+r.entry_extra_cost_usd
        mark()
        locked = LOT_USD
        if r.status == 'unknown':
            charged += r.entry_extra_cost_usd
            counts['unknown'] += 1
            continue
        pnl = LOT_USD*(r.net_return-stress_extra_frac)
        credit = LOT_USD+pnl+r.entry_extra_cost_usd
        if credit < -EPS:
            raise ValueError('price-equivalent credit below zero; stress too large or incompatible costs')
        pending = (r.exit_time, max(0., credit), pnl, True)
    settle(float('inf'))
    return {'free_usd': cash,'locked_principal_usd':locked,'priced_pnl_usd':known_pnl,
            'known_cost_on_other_attempts_usd':charged,'stress_zero_recovery_net_usd':cash-INITIAL_USD,
            'peak_free_cash_drawdown':drawdown,'counts':dict(counts),
            'without_best_priced_pnl_usd':known_pnl-max([0.,*trades])}


def signals(rows, scores, params):
    if params is None:
        return set()
    a,b=params
    return {r.id for r, (n,p) in zip(rows,scores,strict=True) if n>a and p>=b}


def freeze_policy(rows,scores):
    """Prefer WAIT at zero value and reject thresholds dependent on unfinished labels."""
    best = None
    value = (INITIAL_USD, 0)
    for params in MODEL_GRID:
        chosen = signals(rows,scores,params)
        ledger = run_account(rows,chosen)
        x = (round(ledger['free_usd'],10), -len(chosen))
        if x>value:
            best, value = params, x
    return best


def control(rows, selected, count, seed):
    if count < 1:
        raise ValueError('need positive number of randomized paths')
    groups = defaultdict(list)
    totals = Counter()
    for r in rows:
        groups[r.matches()].append(r)
        if r.id in selected:
            totals[r.matches()] += 1
    alternatives = sum(len(groups[k])-n for k,n in totals.items())
    paths=[]
    rng=random.Random(seed)
    for _ in range(count):
        drawn=[]
        for k,n in sorted(totals.items()):
            drawn.extend(rng.sample(groups[k],n))
        drawn.sort(key=lambda r:(r.decision_time,r.id))
        drawn_ids={r.id for r in drawn}
        paths.append((run_account(drawn,drawn_ids),run_account(drawn,drawn_ids,STRESS_EXTRA_FRAC)))
    aggregate=lambda ix: {
        'free_usd_median':median(x[ix]['free_usd'] for x in paths),
        'free_usd_p05':float(np.quantile([x[ix]['free_usd'] for x in paths],.05)),
        'free_usd_p95':float(np.quantile([x[ix]['free_usd'] for x in paths],.95)),
        'priced_pnl_usd_median':median(x[ix]['priced_pnl_usd'] for x in paths),
        'locked_principal_usd_median':median(x[ix]['locked_principal_usd'] for x in paths),
        'attempts_median':median(x[ix]['counts']['attempts'] for x in paths)}
    return {'n_paths':count,'seed':seed,'selected':len(selected),'alternative_rows':alternatives,
            'strata_with_no_alternative':sum(len(groups[k])==n for k,n in totals.items()),
            'base':aggregate(0),'adverse':aggregate(1)}


def day_interval(rows, chosen, count, seed):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r.day].append(r)
    differences=[]
    for day, rr in sorted(grouped.items()):
        selected={r.id for r in rr if r.id in chosen}
        if not selected:
            continue
        random_ref=control(rr,selected,count,seed+day)
        if not random_ref['alternative_rows']:
            continue
        observed=run_account(rr,selected)['free_usd']
        differences.append(observed-random_ref['base']['free_usd_median'])
    out={'days_with_matched_signal_and_alternatives':len(differences),
         'estimand':'mean within-UTC-day end-free-cash contrast, both accounts restart each day; not continuous portfolio CI',
         'mean_usd':None,'p95_interval_usd':None}
    if len(differences)>=5:
        rng=np.random.default_rng(seed)
        sims=np.mean(rng.choice(differences,(2000,len(differences)),replace=True),axis=1)
        out['mean_usd']=float(np.mean(differences))
        out['p95_interval_usd']=[float(x) for x in np.quantile(sims,[.025,.975])]
    return out


def diagnostics(rows,scores):
    p=[]; e=[]
    for r,(n,v) in zip(rows,scores,strict=True):
        if r.exit_available is not None:
            p.append((v-float(r.exit_available))**2)
        if r.net_return is not None:
            e.append(abs(n-r.net_return))
    return {'matured_availability_labels':len(p),'priced_labels':len(e),
            'brier':float(np.mean(p)) if p else None,
            'priced_mae_fraction':float(np.mean(e)) if e else None}


def split_note(rows):
    return {'rows':len(rows),'start':iso_time(rows[0].decision_time),'end':iso_time(rows[-1].decision_time),
            'days':len({r.day for r in rows}),'sources':dict(Counter(r.source for r in rows)),
            'status':dict(Counter(r.status for r in rows))}


def fit_evaluate(args):
    rows,rejects,digest=load_records(args.corpus,allowed_tier=args.tier)
    venue={r.venue for r in rows}
    if len(venue)!=1:
        raise ValueError('analyze each venue separately; do not pool returns or quote assets')
    cv,ct=args.validation_start,args.test_start
    manifest=None
    if args.manifest:
        manifest=json.loads(Path(args.manifest).read_text())
        if manifest.get('corpus_sha256') != digest or manifest.get('tier') != args.tier:
            raise ValueError('manifest corpus digest or tier mismatch')
        if manifest.get('fresh_holdout') is not False:
            raise ValueError('reserved/unknown holdout is not allowed in this runner')
        if manifest.get('execution',{}).get('size_usd') != LOT_USD:
            raise ValueError('incompatible corpus position size')
        split=manifest['split_meta']
        mv,mt=split['validation']['from_s'],split['test']['from_s']
        if cv is not None and (cv,ct)!=(mv,mt):
            raise ValueError('explicit cutoffs do not match frozen manifest')
        cv,ct=mv,mt
    train,valid,test,cv,ct=chronological_split(rows,cv,ct)
    if manifest and any(len(part)!=manifest['split_meta'][k]['decisions'] for k,part in
                        [('train',train),('validation',valid),('test',test)]):
        raise ValueError('manifest and post-dedup split counts disagree')
    usable_valid=[r for r in valid if confirmed_before(r,ct)]
    if not usable_valid:
        raise ValueError('no validation outcomes mature before held test boundary')
    trained={}
    baseline=Baseline().fit(train,cv)
    trained['ridge_logistic']=(baseline.predict,baseline.save)
    transformer_error=None
    if not args.skip_transformer:
        try:
            from .model import SequenceExample,fit_transformer
            def examples(items, labels=False):
                return [SequenceExample(r.steps,r.step_times,r.decision_time,
                    r.net_return if labels else None,
                    r.exit_available if labels else None,
                    r.label_ready_time if labels and r.exit_available is not None else None) for r in items]
            model=fit_transformer(examples(train,True),cv,device=args.device,seed=args.seed,epochs=args.epochs)
            def tp(items):
                return [(p.expected_net_return,p.exit_probability) for p in model.predict(examples(items))]
            trained['transformer']=(tp,getattr(model,'save',None))
        except (ImportError,RuntimeError,ValueError) as err:
            transformer_error=f'{type(err).__name__}: {err}'
    results={'schema':'meme.sequence-retrain.results.v1',
             'tier':args.tier,'venue':next(iter(venue)),'sha256_corpus':digest,
             'seed':args.seed,'contract':{'initial_usd':INITIAL_USD,'lot_usd':LOT_USD,'one_position':True,
               'base_costs':'fraction from accepted corpus; archive values scenario only','adverse_extra_roundtrip_fraction':STRESS_EXTRA_FRAC,
               'same_second_order':'cannot prove, must wait','unknown_zero_recovery_is_stress':True},
             'splits':{k:split_note(v) for k,v in [('train',train),('validation',valid),('test',test)]},
             'exclusions':rejects,'train_matured':sum(confirmed_before(r,cv) for r in train),
             'validation_matured_n':len(usable_valid),'transformer_unavailable':transformer_error,
             'cutoffs_utc':[iso_time(cv),iso_time(ct)],
             'cost_scenario':manifest['execution'] if manifest else None,
             'economic_promotion':False,'policies':{}}
    def policy(name,selected):
        base=run_account(test,selected); adverse=run_account(test,selected,STRESS_EXTRA_FRAC)
        results['policies'][name]={'base':base,'adverse':adverse,
                                    'matched_random':control(test,selected,args.mc,args.seed),
                                    'day_block':day_interval(test,selected,min(args.mc,200),args.seed)}
    frozen={}
    for name,(predict,save) in trained.items():
        validation_scores=predict(valid)
        # Keep the entire decision stream; no dropping immature trades. Remove clean
        # labels only by truncating the calibration horizon and conservatively lock
        # orders whose closure wasn't observable at the boundary.
        eligible_prices={r.id for r in usable_valid}
        from dataclasses import replace
        bounded=[r if r.id in eligible_prices else
                 replace(r,status='unknown',exit_time=None,net_return=None,exit_available=None)
                    if r.entry_time is not None and r.entry_time<ct else
                 replace(r,status='no_fill',entry_time=None,exit_time=None,net_return=None,exit_available=None,
                         deadline_time=ct,entry_extra_cost_usd=0.,no_fill_cost_usd=0.) for r in valid]
        frozen[name]=freeze_policy(bounded,validation_scores)
        if args.candidate_dir and save is not None:
            Path(args.candidate_dir).mkdir(parents=True,exist_ok=True)
            save(Path(args.candidate_dir)/(name+('.json' if name=='ridge_logistic' else '.pt')))
    results['freeze_sha256']=sha256(json.dumps({'grid':MODEL_GRID,'parameters':frozen,'seed':args.seed,
        'boundaries':[cv,ct],'tier':args.tier,'candidate_names':list(frozen)},
        separators=(',',':'),sort_keys=True).encode()).hexdigest()
    if args.freeze_out:
        with Path(args.freeze_out).open('x') as out:
            json.dump({'freeze_sha256':results['freeze_sha256'],'policies':frozen,
                       'boundaries':[cv,ct],'seed':args.seed,'grid':MODEL_GRID}, out, indent=2)
            out.write('\n')
    # Evaluate outer outcomes only after freezing validation choices.
    policy('wait',set())
    # Simple causal predecision rule from archive feature bins: >=10 past trades and
    # depth >=33 SOL (thresholds fixed, neither selected on the outer file).
    fixed={r.id for r in test if r.depth_sol is not None and r.depth_sol>=33 and
           sum(math.expm1(max(0.,min(10.,x[0]))) for x in r.steps) >= 10-EPS}
    policy('fixed_activity',fixed)
    for name,(predict,_) in trained.items():
        scores=predict(test)
        policy(name,signals(test,scores,frozen[name]))
        results['policies'][name]['frozen_parameters']=frozen[name]
        results['policies'][name]['predictive_diagnostics']=diagnostics(test,scores)
        results['policies'][name]['ungated_positive_predictions']=sum(int(a>0) for a,b in scores)
    return results


def parse_day(s):
    d=datetime.fromisoformat(s)
    if d.tzinfo is None:
        d=d.replace(tzinfo=timezone.utc)
    return int(d.timestamp())


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--manifest')
    p.add_argument('--freeze-out',help='Write a new immutable threshold record before outer evaluation.')
    p.add_argument('--tier', choices=['archive_proxy','synthetic'], default='archive_proxy',
                   help='Only evidence-limited development tiers are intentionally supported.')
    p.add_argument('--validation-start',type=parse_day)
    p.add_argument('--test-start',type=parse_day)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--mc',type=int,default=400)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--candidate-dir',help='Optional separate user-supplied artifact directory. Never use live weights.')
    p.add_argument('--skip-transformer',action='store_true')
    a=p.parse_args(argv)
    if a.epochs<1 or a.mc<1:
        p.error('epochs and Monte Carlo count must be positive')
    if a.candidate_dir:
        candidate=Path(a.candidate_dir)
        repo=Path(__file__).resolve().parents[2]
        if candidate.exists() or candidate.resolve().is_relative_to(repo):
            p.error('candidate-dir must be a new directory outside the repository')
    try:
        out=fit_evaluate(a)
    except (ValueError,OSError) as exc:
        p.exit(2,f'Retraining stopped: {exc}\n')
    Path(a.out).write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(f"{out['splits']['test']['rows']} held development rows; promotion forbidden ({out['tier']}).")


if __name__ == '__main__':
    main()
