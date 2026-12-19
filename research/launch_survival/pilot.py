"""Pinned archive replay; only aggregate metrics and an anonymous score example leave this CLI."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

P = json.loads(Path(__file__).with_name('protocol.json').read_text())
BOUNDS = tuple(s * 1000 for s in P['boundaries_seconds'])
A, B, C = (P[k] for k in ('label_from_ms', 'label_point_ms', 'label_until_ms'))
SEED = P['seed']
FEATURES = ('trades', 'secs', 'log_volume', 'buy_share', 'volume_second_half_share',
            'count_second_half_share', 'return_log', 'range_log', 'late_age_s',
            'early_secs', 'any_print')
NATIVE = {'So11111111111111111111111111111111111111112', None}
SPLITS = ('train', 'validation', 'test')


def reasonable_id(sig):
    return isinstance(sig, str) and 60 <= len(sig) <= 100 and len(set(sig)) > 1


def split_for(t):
    for name, first, last in zip(SPLITS, BOUNDS, BOUNDS[1:]):
        if first <= t and t + C <= last:
            return name
    return None


def positive_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def valid_native_create(row):
    return 'quote' in row and row['quote'] in NATIVE and positive_number(row.get('vs'))


def is_native_trade(row):
    return row.get('quote') in NATIVE and all(positive_number(row.get(k)) for k in ('sol', 'vs', 'vt'))


def feature_vector(rows, origin):
    pre = [r for r in rows if origin <= r[0] < origin + P['observation_ms']]
    vol = sum(r[4] for r in pre)
    n = len(pre)
    secs = {int((r[0] - origin) // 1000) for r in pre}
    prices = [r[5] for r in pre]
    return [
        n, len(secs), math.log1p(vol),
        sum(r[4] for r in pre if r[3] == 'buy') / vol if vol else 0,
        sum(r[4] for r in pre if r[0] >= origin + 30000) / vol if vol else 0,
        sum(r[0] >= origin + 30000 for r in pre) / n if n else 0,
        math.log(prices[-1] / prices[0]) if n else 0,
        math.log(max(prices) / min(prices)) if n else 0,
        (origin + 60000 - pre[-1][0]) / 1000 if n else 60,
        sum(s < 10 for s in secs), bool(pre),
    ]


def covered(t0, t1, occupied):
    bins = range(t0 // 1000, (t1 - 1) // 1000 + 1)
    return sum(i in occupied for i in bins) / len(bins) >= P['global_nonempty_anchor_fraction']


def targets(rows, t):
    ts = [r[0] for r in rows]
    low, high = bisect_left(ts, t + A), bisect_left(ts, t + C)
    first, end = bisect_left(ts, t + P['reference_from_ms']), bisect_left(ts, t + 60000)
    if low == high:
        return 0, None, 'no_outcome_price'
    if first == end:
        return 1, None, 'no_reference_price'
    near = min(rows[low:high], key=lambda r: (abs(r[0] - t - B), r[:3]))
    return 1, int(near[5] > rows[end - 1][5]), None


def dataset(path):
    with open(path, 'rb') as raw:
        if hashlib.file_digest(raw, 'sha256').hexdigest() != P['sha256']:
            raise ValueError('Source SHA does not match the preregistered archive')
    creates, trades, gaps, ended, uncertain = {}, {}, [], {}, set()
    seen, dup, occupied, other = Counter(), set(), set(), defaultdict(list)
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            d = json.loads(line); kind = d['type']; seen[kind] += 1
            if kind == 'gap':
                if type(d.get('from')) is not int or type(d.get('to')) is not int or d['to'] <= d['from']:
                    raise ValueError('Invalid source gap')
                gaps.append((d['from'], d['to']))
                continue
            t, mint = d.get('t'), d.get('mint')
            if type(t) is not int or not isinstance(mint, str):
                continue
            if kind == 'create':
                new = (t, d.get('sig'), valid_native_create(d))
                if mint in creates and creates[mint] != new:
                    uncertain.add(mint)
                else:
                    creates[mint] = new
            if kind in ('complete', 'migrate'):
                ended[mint] = min(ended.get(mint, t), t)
            if kind != 'trade':
                continue
            sig, idx, slot, off = (d.get(k) for k in ('sig', 'i', 'slot', 'off'))
            if not reasonable_id(sig) or any(type(x) is not int or x < 0 for x in (idx, slot, off)):
                seen['invalid_trade_identity'] += 1; other[mint].append(t); continue
            occupied.add(t // 1000)
            side = d.get('side')
            if not is_native_trade(d) or side not in ('buy','sell'):
                other[mint].append(t); continue
            mark = d['vs'] / d['vt']
            record = (mint, t, slot, (off, idx), side, d['sol'], mark)
            key = (sig, idx)
            if key in trades:
                if trades[key] != record:
                    dup.add(key); other[mint].append(t)
                seen['duplicate_trade_key'] += 1
            else:
                trades[key] = record
    by_mint = defaultdict(list)
    for k, r in trades.items():
        mint, *rest = r
        if mint not in creates:
            continue
        if k in dup:
            other[mint].append(rest[0])
        else:
            by_mint[mint].append(tuple(rest))
    del trades
    result, drop, purge = [], Counter(), defaultdict(Counter)
    for mint, (t, sig, nat) in sorted(creates.items(), key=lambda p:p[1][0]):
        name = split_for(t)
        audit_split = None
        if name is None:
            drop['purged_boundary'] += 1
            audit_split=next((key for key,lo,hi in zip(SPLITS,BOUNDS,BOUNDS[1:]) if lo<=t<hi),'outside')
            purge[audit_split]['excluded_launches']+=1
            if audit_split=='outside' or t+C>BOUNDS[-1]:
                purge[audit_split]['outside_full_source']+=1
                continue
        def rejected(reason):
            if audit_split is not None:
                purge[audit_split][reason]+=1
            else:
                drop[reason]+=1
        if not nat or mint in uncertain or not reasonable_id(sig):
            rejected('unproven_source_native_create'); continue
        if any(t < right and t+C > left for left, right in gaps):
            rejected('known_drop_interval'); continue
        if not covered(t, t+60000, occupied) or not covered(t+A, t+C, occupied):
            rejected('sparse_global_tape'); continue
        if ended.get(mint, t+C) < t+C:
            rejected('competing_completion_or_migration'); continue
        if any(t <= a < t+C for a in other[mint]):
            rejected('invalid_or_other_quote_event'); continue
        rows = sorted(by_mint[mint], key=lambda r:r[:3])
        # Ambiguous chronological keys within either priced endpoint are censored.
        if len({r[:3] for r in rows if t<=r[0]<t+C}) != sum(t<=r[0]<t+C for r in rows):
            rejected('ambiguous_event_order'); continue
        act, growth, reason = targets(rows, t)
        if audit_split is not None:
            purge[audit_split]['observed_activity_labels']+=1
            purge[audit_split]['observed_activity_positives']+=act
            purge[audit_split]['conditional_growth_labels']+=int(growth is not None)
            purge[audit_split]['conditional_growth_positives']+=growth or 0
            continue
        if reason:
            drop['growth_'+reason] += 1
        result.append((name, t, feature_vector(rows, t), act, growth))
    return result, dict(source_rows=seen, censorship=dict(drop), purged_boundary_audit_only={k:dict(v) for k,v in purge.items()}, declared_gap_durations_ms=[b-a for a,b in gaps])


def evaluate(rows, learner):
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, log_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from . import evaluation as ev

    def boosted():
        if learner == 'lightgbm':
            from lightgbm import LGBMClassifier
            return LGBMClassifier(n_estimators=100, learning_rate=.05, num_leaves=7,
                max_depth=3, min_child_samples=20, random_state=SEED, n_jobs=1, verbosity=-1)
        if learner == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier(n_estimators=100, learning_rate=.05, max_depth=3,
                tree_method='hist', objective='binary:logistic', n_jobs=1, random_state=SEED)
        return HistGradientBoostingClassifier(max_iter=100, learning_rate=.05,
            max_leaf_nodes=7, max_depth=3, min_samples_leaf=20, l2_regularization=1,
            early_stopping=False, random_state=SEED)

    def logistic():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., random_state=SEED))

    out, predictions = {}, {}
    for key, off in (('activity',3), ('growth_conditioned_on_observed_prices',4)):
        by={s:[r for r in rows if r[0]==s and r[off] is not None] for s in SPLITS}
        split={s:dict(n=len(v),pos=sum(r[off] for r in v)) for s,v in by.items()}
        gate=ev.status([r[off] for r in by['test']],[r[1] for r in by['test']],
                       [r[off] for r in by['validation']])
        out[key] = {'splits':split,'evidence':gate}
        if any(min(v['pos'],v['n']-v['pos']) < P['minimum_model_fit_class'] for v in split.values()):
            out[key]['state']='insufficient_label_classes'; continue
        X = {s:np.array([r[2] for r in v],dtype=float) for s,v in by.items()}
        Y = {s:np.array([r[off] for r in v],dtype=int) for s,v in by.items()}
        out[key]['state']='scored'
        models={'prevalence':(DummyClassifier(strategy='prior'),slice(None)),
                'volume_logistic':(logistic(),[2]),
                'full_logistic':(logistic(),slice(None)),
                learner:(boosted(),slice(None))}
        metrics={}
        # Freeze example from first eligible test prefix independently of scores and labels.
        sample=next(r for r in rows if r[0]=='test')
        for label,(fit,cols) in models.items():
            fit.fit(X['train'][:,cols],Y['train'])
            def score(v):
                if label=='lightgbm':
                    return fit.booster_.predict(v[:,cols],num_threads=1)
                return fit.predict_proba(v[:,cols])[:,1]
            q=score(X['test'])
            val=score(X['validation'])
            v=np.clip(val,1e-6,1-1e-6)
            calib=LogisticRegression(C=1.,random_state=SEED).fit(np.log(v/(1-v))[:,None],Y['validation'])
            def probability(x):
                x=np.clip(x,1e-6,1-1e-6)
                return calib.predict_proba(np.log(x/(1-x))[:,None])[:,1]
            qc=probability(q)
            metrics[label]={'ap':float(average_precision_score(Y['test'],q)),
                'auc':float(roc_auc_score(Y['test'],q)),
                'brier':float(brier_score_loss(Y['test'],q)),
                'brier_calibrated_validation':float(brier_score_loss(Y['test'],qc)),
                'logloss_calibrated_validation':float(log_loss(Y['test'],qc)),
                'top10':ev.precision_recall_at_tenth(Y['test'],q),
                'by_utc_day':ev.daily_metrics(Y['test'],q,qc,[r[1] for r in by['test']]),
                'day_block_ci':ev.day_block_ci(Y['test'],q,qc,[r[1] for r in by['test']],seed=SEED)}
            if label in (learner,'full_logistic'):
                demo=score(np.array([sample[2]],dtype=float))
                predictions.setdefault(key,{})[label]=float(probability(demo)[0])
        out[key]['metrics']=metrics
        per_model={name:m['day_block_ci'] for name,m in metrics.items()}
        if all(v is not None for v in per_model.values()):
            gate['day_block_ci']=per_model
    return out, predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tape')
    parser.add_argument('--pumpdata',nargs=3,metavar=('TRADE','LAUNCH','GRADUATION'))
    parser.add_argument('--out',required=True)
    parser.add_argument('--validation-diagnostic',action='store_true')
    parser.add_argument('--learner',choices=['lightgbm','xgboost','hist_gradient_boosting'],default='lightgbm')
    args=parser.parse_args()
    if bool(args.tape)==bool(args.pumpdata):
        parser.error('Choose exactly one corpus')
    if args.pumpdata:
        from . import pumpdata
        rows, audit=pumpdata.dataset(*args.pumpdata)
        digest=pumpdata.Q['path_hashes']['trade']
    else:
        rows, audit=dataset(args.tape)
        digest=P['sha256']
    results, example=evaluate(rows,args.learner)
    report={'contract':'launch-survival-v1','sha256':digest,
        'model':args.learner,'audit':audit,'heads':results,'archive_example':example}
    if args.validation_diagnostic:
        from .regularization import validation_diagnostic
        report['regularization_diagnostic']=validation_diagnostic(rows)
    Path(args.out).write_text(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    main()
