"""Register one rejected archive hint for a future, independently recorded paper test."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import math

import numpy as np

from research.marathon_rules.run import primitive_features, save_frozen
from research.sequence_retrain.run import load_records

CORPUS_SHA = '17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e'
ORIGINAL_PROTOCOL_SHA = 'ffd116d79129bf3f2fb7e3ae4689081ca993c622d6c98a8f1c769bcb41171f46'
SCHEMA = 'meme.marathon.acceleration-prospective.v1'
Q = .82

def register(corpus,manifest):
    m=json.loads(Path(manifest).read_bytes())
    if m.get('corpus_sha256')!=CORPUS_SHA or m.get('fresh_holdout') is not False:
        raise ValueError('only pinned reused archive-derived training corpus')
    rr,_,digest=load_records(corpus)
    if digest!=CORPUS_SHA:
        raise ValueError('pinned corpus hash mismatch')
    threshold_values=[]
    train_end=m['split_meta']['validation']['from_s']
    train_only=[r for r in rr if r.decision_time<train_end]
    expected=m['split_meta']['train']['decisions']
    if len(train_only)!=expected:
        raise ValueError('pinned training count mismatch')
    for r in train_only:
        f,_=primitive_features(r)
        if f:
            threshold_values.append(tuple(f[k] for k in ('accel','flow_tail')))
    a,b=zip(*threshold_values)
    assert Q==.82
    # Bank B quantile was fit on the distribution of min(empirical marginal percentile)
    # across training rows; it is NOT equal to the nominal 0.82.
    from research.marathon_rules.run import percentile
    av,bv=np.asarray(a),np.asarray(b)
    score=np.minimum(percentile(av,av),percentile(bv,bv))
    actual=float(np.nanquantile(score,Q))
    def actual_cut(values):
        x=np.sort(values[np.isfinite(values)])
        pos=math.floor(actual*len(x))+1  # strict F(x)>actual
        # exact comparator agrees with floating division even at a machine integer boundary
        while pos>1 and (pos-1)/len(x)>actual:
            pos-=1
        while pos<=len(x) and pos/len(x)<=actual:
            pos+=1
        return float(x[pos-1]) if pos<=len(x) else None
    a_cut,b_cut=actual_cut(av),actual_cut(bv)
    if a_cut is None or b_cut is None or not np.array_equal(
        ((av>=a_cut)&(bv>=b_cut)), score>actual,
    ):
        raise ValueError('trained CDF conversion did not preserve the training calibration')
    return {'schema':SCHEMA,'status':'UNRUN_REQUIRES_NEW_CAUSAL_RECORDING',
        'model_freeze':{'archive_train_count':len(train_only),'archive_train_before':train_end,
            'corpus_sha256':CORPUS_SHA,'original_proxy_protocol_sha256':ORIGINAL_PROTOCOL_SHA,
            'rule':'bank B accel_plus_flow parameter variant q=.82; no refit',
            'features':['past last-minus-early price velocity','later-half SOL-signed volume share'],
            'min_empirical_cdf_cutoff_strict':actual,
            'exact_feature_cutoffs_inclusive':{'accel':a_cut,'flow_tail':b_cut}},
        'entry':{'market':'native SOL Pump.fun only','action':'paper-only',
            'past_window_s':15,'delay_s':2,'grace_s':1,'lot_usd':.75},
        'exit':{'hold_s':5,'grace_s':3,'one_position':True,'start_usd':20.,
            'unknown':'lock until session end, separate zero-recovery stress',
            'fee_baseline':'capture quote/venue/network and model own size; missing component is ineligible',
            'fee_stress_extra_pct_points':2.},
        'evidence':{'source':'strictly new recorded read-only paper sessions only',
            'min_independent_complete_utc_dates':5,'min_priced_exits_whole_replay':30,
            'required_quote_clocks':['receive','decode','proof_ready','publication','decision'],
            'clock_order':'same verified monotonic domain and same-event causal ties; proof/publication cannot follow decision',
            'no_archive_receipt_proxy':True,
            'analyze_market_strata':'date, hour, strictly prior depth and activity, native SOL venue, measured quote readiness',
            'common_support':'filter and log opportunity strata with <2 possible entries or competing policies; if any selected-match stratum has zero alternatives, fail closed instead of changing rule',
            'fixed_controls':['WAIT','matched random 1,000 repeats seeded 716409'],
            'success':'priced net and adverse free cash positive; candidate better than matched random; day-block 95% lower contrast >0; positive after dropping best contribution',
            'rejected_prior_evidence':'Oct 15 was reused; early had saturated stratum and incomparable attempt counts; late just 6 priced exits; do not use either as confirmation'},
        'seal':'No August access needed; no actual order submission or weighting changes.',
    }

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',required=True,type=Path)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    protocol=register(a.corpus,a.manifest)
    print(json.dumps({'sha256':save_frozen(a.out,protocol),'status':protocol['status']}))

if __name__=='__main__':
    main()
