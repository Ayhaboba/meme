"""Frozen offline test. Historical proxy only; no live orders or promotion."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor

from research.sequence_retrain import run as harness

PREREG = Path(__file__).with_name('prereg.json')
PREREG_SHA = '04ccfcc465d0b636b0a60181373592c27b07eb68b5890982582fcf019eed81fd'


def strict_depth(row):
    """Last occupied archived bucket strictly before decision; never t's depth."""
    return replace(row, depth_sol=next((math.expm1(s[5]) for t, s in
        reversed(tuple(zip(row.step_times, row.steps, strict=True)))
        if t < row.decision_time and s[6] == 1.), None))


def scenario_y(row, extra):
    """USD per scheduled attempt, after modeled fees; unknown = stress only."""
    if row.status == 'closed':
        return harness.LOT_USD * (row.net_return - extra)
    if row.status == 'unknown':
        return -harness.LOT_USD - row.entry_extra_cost_usd
    return -row.no_fill_cost_usd


def weights_at(query_leaves, leaf_maps, n):
    # Meinshausen §§2–3: each tree gets 1/k mass, each original training row
    # in that cell gets an equal share, even if not in its bootstrap draw.
    w = np.zeros(n)
    for leaf, leaf_map in zip(query_leaves, leaf_maps, strict=True):
        idx = leaf_map[leaf]
        w[idx] += 1. / (len(idx) * len(leaf_maps))
    return w


def quantile(values, w, p):
    keep = w > 0
    values, w = values[keep], w[keep]
    order = np.argsort(values, kind='stable')
    cdf = np.cumsum(w[order])
    return float(values[order[min(len(order)-1, np.searchsorted(cdf, p*w.sum(), side='left'))]])


def score(w, y, base, closed, unknown):
    priced = float(w @ closed)
    gross_priced = float(w[closed] @ base[closed])
    penalty = float(w[unknown] @ y[unknown])
    adverse = float(w @ y)
    return {
        'priced_mass': priced, 'unknown_mass': float(w @ unknown),
        'priced_base_conditional_usd': gross_priced / priced if priced else None,
        'priced_base_contribution_usd': gross_priced, 'unknown_contribution_usd': penalty,
        'base_stress_expected_usd': float(w @ base), 'adverse_expected_usd': adverse,
        'robust_adverse_score_usd': adverse - max(0., float(np.max(w*y))),
        'ess': float(1./(w@w)), 'q90_adverse_usd': quantile(y,w,.9)
    }


class Forest:
    def fit(self, train, p):
        x = np.asarray([harness.features(r) for r in train])
        self.base = np.asarray([scenario_y(r, 0.) for r in train])
        self.y = np.asarray([scenario_y(r,p['stress_extra_fraction']) for r in train])
        self.closed = np.asarray([r.status == 'closed' for r in train])
        self.unknown = np.asarray([r.status == 'unknown' for r in train])
        self.fit_model = RandomForestRegressor(
            n_estimators=p['trees'], min_samples_leaf=p['leaf_min'], max_depth=p['max_depth'],
            max_features=p['max_features'], bootstrap=p['bootstrap'], random_state=p['seed'], n_jobs=4,
        ).fit(x,self.y)
        self.maps = [{int(k): np.flatnonzero(col == k) for k in np.unique(col)}
                     for col in self.fit_model.apply(x).T]
        return self

    def predict(self, rows):
        leaves = self.fit_model.apply(np.asarray([harness.features(r) for r in rows]))
        return [score(weights_at(q,self.maps,len(self.y)),self.y,self.base,self.closed,self.unknown) for q in leaves]


def summarize(rows, scores, p):
    def passes(s):
        return s['ess'] >= p['min_ess'] and s['robust_adverse_score_usd'] > 0.
    selected = {r.id for r, s in zip(rows,scores,strict=True) if passes(s)}
    official = harness.run_account(rows,selected)
    adverse = harness.run_account(rows,selected,p['stress_extra_fraction'])
    def best_removed(a):
        top = a['priced_pnl_usd'] - a['without_best_priced_pnl_usd']
        return a['free_usd'] - top
    def add_robust(a):
        return dict(a,free_usd_without_best_priced_contribution=best_removed(a))
    def compare_for_diagnosis(inds):
        rr = [rows[i] for i in inds]
        if not rr:
            return dict(n=0)
        return dict(n=len(rr), status=dict(Counter(r.status for r in rr)),
                    mean_adverse_attempt_utility_usd=float(np.mean([scenario_y(r,p['stress_extra_fraction']) for r in rr])))
    uncapped = sorted(range(len(rows)), key=lambda i:(-scores[i]['robust_adverse_score_usd'], rows[i].id))
    above = lambda name: sum(s[name] is not None and s[name]>0 for s in scores)
    nums = ('priced_mass', 'unknown_mass','priced_base_contribution_usd','unknown_contribution_usd',
            'base_stress_expected_usd','adverse_expected_usd','robust_adverse_score_usd','ess')
    return {
        'forecast_counts':{'positive_priced_only':above('priced_base_conditional_usd'),
            'positive_q90':above('q90_adverse_usd'),
            'positive_base_joint':above('base_stress_expected_usd'),
            'positive_adverse_joint':above('adverse_expected_usd'),
            'positive_after_largest_contribution':above('robust_adverse_score_usd'),
            'ess_pass':sum(s['ess'] >= p['min_ess'] for s in scores), 'signals':len(selected)},
        'forecast_medians':{k:float(np.median([s[k] for s in scores])) for k in nums},
        'max_gate_score_usd':max(s['robust_adverse_score_usd'] for s in scores),
        'base':add_robust(official),'adverse':add_robust(adverse),
        'wait':harness.run_account(rows,set()),
        'matched_random_comparable':bool(selected),
        'matched_random':harness.control(rows,selected,p['random_paths'],p['seed']),
        'day_interval':harness.day_interval(rows,selected,200,p['seed']),
        'descriptive_top_tenth_not_a_policy': compare_for_diagnosis(uncapped[:len(rows)//10]),
        'descriptive_all_opportunities':compare_for_diagnosis(uncapped),
    }


def run(path, manifest_path):
    raw=PREREG.read_bytes()
    if sha256(raw).hexdigest()!=PREREG_SHA:
        raise ValueError('prereg differs from frozen bytes')
    p=json.loads(raw)
    manifest=json.loads(Path(manifest_path).read_text())
    digest=manifest.get('corpus_sha256')
    accepted = {p['augmented_sha256']:'augmented_primary',p['core_sha256']:'core_sensitivity'}
    if digest not in accepted or manifest.get('fresh_holdout') is not False:
        raise ValueError('not a pinned reused development corpus')
    # Read only approved input. The manifest is checked first and data hash before parsing.
    with Path(path).open('rb') as f:
        if sha256_stream(f) != digest:
            raise ValueError('input digest does not match pinned corpus')
    rows,rejects,actual=harness.load_records(path)
    if actual!=digest or manifest.get('execution',{}).get('size_usd') != harness.LOT_USD:
        raise ValueError('manifest mismatch')
    if len({r.venue for r in rows}) != 1:
        raise ValueError('do not pool venues')
    train,valid,test,cv,ct=harness.chronological_split(rows,p['valid_start'],p['test_start'])
    if [len(x) for x in (train,valid,test)] != [manifest['split_meta'][k]['decisions'] for k in ('train','validation','test')]:
        raise ValueError('row counts do not match split manifest')
    train=[r for r in train if harness.confirmed_before(r,cv)]
    if not train:
        raise ValueError('no mature training outcomes')
    # Fees, labels and model parameters are already frozen. Validation is not used to fit,
    # tune or select. Remove labels crossing test clock before calibration diagnostics.
    valid=[strict_depth(r) for r in valid if harness.confirmed_before(r,ct)]
    test=[strict_depth(r) for r in test]
    forest=Forest().fit(train,p)
    return {'experiment':accepted[digest], 'prereg_sha256':PREREG_SHA,'corpus_sha256':digest,
            'counts':{'train':len(train),'validation':len(valid),'test':len(test)},
            'status_train':dict(Counter(r.status for r in train)),
            'validation':summarize(valid,forest.predict(valid),p),
            'test':summarize(test,forest.predict(test),p),'rejected_input_rows':rejects,
            'economic_promotion':False,'live_causal_inference':False}


def sha256_stream(handle):
    digest=sha256()
    for chunk in iter(lambda:handle.read(1<<20),b''):
        digest.update(chunk)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('corpus')
    parser.add_argument('manifest')
    args=parser.parse_args()
    print(json.dumps(run(args.corpus,args.manifest),indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
