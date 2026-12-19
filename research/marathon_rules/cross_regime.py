"""Cross-token context from prior, distinct archive opportunities; never same-time peers."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from research.marathon_rules.run import canon, passes, primitive_features, save_frozen, screen, SEED
from research.sequence_retrain.run import LOT_USD, chronological_split, confirmed_before, load_records

WINDOW_S=60
MIN_PEERS=4
MIN_TRAIN_FOR_ESTIMATE=50
N_CONTROLS=128
REGIMES=(
    ('broad_bid','mean_flow','high','positive cross-token buying flow favors follow-through'),
    ('broad_offer','mean_flow','low','cross-token sell pressure favors survivor reversal'),
    ('dispersion','return_dispersion','high','dispersed price paths expose idiosyncratic opportunities'),
    ('directional_day','price_positive_share','high','broad continuous appreciation rewards confirmation'),
    ('activity_wave','peer_count','high','bursts of other eligible markets indicate attention concentration'),
    ('quieter_market','peer_count','low','quieter attention state may reward only localized signals'),
    ('capital_weighted','mean_depth','high','above-normal recent virtual depth may improve completion'),
    ('broad_participation','mean_breadth','high','higher peer breadth may coincide with increased exit opportunity'),
)
TOKEN=(
    ('price_continuation','r_full','token cumulative price continuation'),
    ('price_contrarian','fade','token very recent price reversal'),
    ('cash_pressure','flow_tail','token late cash pressure'),
    ('buyer_base','breadth','token broader buyer-seconds'),
    ('reclaim_low','low_reclaim','token reclaim at local lows'),
)
RELATIVE=(
    ('return_above_market','r_full',1,'positive market-relative price strength continues'),
    ('return_below_market','r_full',-1,'below-market underperformance reverses'),
    ('accel_above_market','accel',1,'excess price velocity acceleration predicts continuation'),
    ('reserve_above_market','depth',1,'greater virtual reserve than contemporaneous-observed peers improves exits'),
    ('reserve_accel_above_market','depth_change',1,'faster reserve replenishment than peers persists'),
    ('late_flow_above_market','flow_tail',1,'market-relative recent buying persists'),
    ('flow_change_above_market','flow_accel',1,'idiosyncratic acceleration in signed volume share persists'),
    ('breadth_above_market','breadth',1,'rising above peer buyer-seconds identifies wider durable demand'),
    ('diffusion_above_market','diffusion',1,'broader engagement per SOL than comparable peers predicts resilience'),
    ('volume_above_market','volume_growth',1,'idiosyncratic volume growth instead of crowd-wide growth'),
    ('variance_below_market','stability',1,'contained return variance vs peers implies stronger price discovery'),
    ('freshness_above_market','fresh',1,'fresher quoted updates than peers suggests healthier exits'),
)
KEYS=tuple(dict.fromkeys([*(k for _,k,_ in TOKEN),*(k for _,k,_,_ in RELATIVE),'r_full','flow','depth','breadth']))

def protocol(digest,cv,ct):
    return {'schema':'meme.marathon.cross-regime.v1','read_reused_archive_only':True,
            'window_seconds':WINDOW_S,'min_other_prior_peers':MIN_PEERS,'corpus_sha256':digest,
            'validation_start':cv,'test_start':ct,'min_train_for_quantile':MIN_TRAIN_FOR_ESTIMATE,
            'peer_scope':'same source and venue; strictly earlier archive decision seconds, not same-second',
            'features':'prior-only token features; cross-token context is conditional on archive opportunity tape, not whole market',
            'conditionals':REGIMES,'token_scores':TOKEN,'relative_scores':RELATIVE,
            'moderator_train_quantile':.5,'signal_train_quantile':.90,
            'relative_formula':'direction times own-minus-peer-median normalized by contemporaneous peer MAD plus fixed scale floor',
            'relative_scale_floor':.001,'seed':SEED,'controls':N_CONTROLS,
            'registered_after':'after earlier banks; distinct features, reused Oct exploratory',
            'gate':'same selection as A-D; no live enable, no archived data as causal receipt evidence'}

def prefix_peer_indices(times):
    return [(bisect_left(times,t-WINDOW_S),bisect_left(times,t)) for t in times]

def peer_summary(others, index):
    good_p=others[:,index['r_full']]
    good_p=good_p[np.isfinite(good_p)]
    flows=others[:,index['flow']]
    depths=others[:,index['depth']]
    breadth=others[:,index['breadth']]
    def mean4(x):
        x=x[np.isfinite(x)]
        return np.mean(x) if len(x)>=MIN_PEERS else math.nan
    return {'peer_count':len(others),'mean_flow':mean4(flows),'mean_depth':mean4(depths),
            'mean_breadth':mean4(breadth),'return_dispersion':np.std(good_p) if len(good_p)>=MIN_PEERS else math.nan,
            'price_positive_share':mean4(np.where(np.isfinite(others[:,index['r_full']]),
                (others[:,index['r_full']]>0).astype(float),math.nan))}

def compute(rows):
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[(r.source,r.venue)].append((i,r))
    output=[None]*len(rows)
    index={k:j for j,k in enumerate(KEYS)}
    for group in groups.values():
        group.sort(key=lambda ir:(ir[1].decision_time,ir[1].id))
        primitive=[primitive_features(r) for _,r in group]
        mat=np.array([[f.get(k,math.nan) for k in KEYS] for f,_ in primitive],dtype=float)
        t=[r.decision_time for _,r in group]
        pairs=prefix_peer_indices(t)
        for ii,(i,r) in enumerate(group):
            lo,hi=pairs[ii]
            f,d=primitive[ii]
            out=row=replace(r,depth_sol=d)
            if hi-lo<MIN_PEERS:
                output[i]=(row,f,{},{}); continue
            context=peer_summary(mat[lo:hi],index)
            relatives={}
            for name,key,sign,_ in RELATIVE:
                peer=mat[lo:hi,index[key]]
                peer=peer[np.isfinite(peer)]
                own=f.get(key,math.nan)
                if len(peer)<MIN_PEERS or not math.isfinite(own):
                    continue
                center=np.median(peer)
                scale=.001+np.median(abs(peer-center))
                relatives[name]=float(sign*(own-center)/scale)
            output[i]=(row,f,context,relatives)
    return output

def numeric(rows,part,key):
    return np.array([el[part].get(key,math.nan) for el in rows],dtype=float)

def prepared(tr,va,te):
    for regime,mkey,side,memo in REGIMES:
        mt,mv,me=(numeric(x,2,mkey) for x in (tr,va,te))
        mod=float(np.nanmedian(mt))
        if not math.isfinite(mod):
            raise ValueError('unsupported training moderator '+regime)
        for token,key,tmemo in TOKEN:
            xt,xv,xe=(numeric(x,1,key) for x in (tr,va,te))
            eligibility=[np.isfinite(x)&np.isfinite(m)&(m>=mod if side=='high' else m<mod)
                for x,m in zip((xt,xv,xe),(mt,mv,me),strict=True)]
            if eligibility[0].sum()<MIN_TRAIN_FOR_ESTIMATE:
                yield (token+'__'+regime,memo,tmemo,None,eligibility,None)
                continue
            threshold=float(np.nanquantile(xt[eligibility[0]],.9))
            mv_e,mt_e=eligibility[1:]
            yield token+'__'+regime,memo,tmemo,threshold,eligibility,[(xv>threshold)&mv_e,(xe>threshold)&mt_e]
    for name,key,sign,memo in RELATIVE:
        xt,xv,xe=(numeric(x,3,name) for x in (tr,va,te))
        eligibility=[np.isfinite(x) for x in (xt,xv,xe)]
        if eligibility[0].sum()<MIN_TRAIN_FOR_ESTIMATE:
            yield name,'peer-relative state',memo,None,eligibility,None
            continue
        threshold=float(np.nanquantile(xt[eligibility[0]],.9))
        yield name,'peer-relative state',memo,threshold,eligibility,[xv>threshold,xe>threshold]

def evaluate(corpus,manifest_path,frozen_path,out,ledger):
    manifest=json.loads(manifest_path.read_bytes())
    if manifest.get('fresh_holdout') is not False or manifest.get('tier')!='archive_proxy':
        raise ValueError('only reused archive allowed')
    if manifest['execution']['size_usd']!=LOT_USD:
        raise ValueError('position size mismatch')
    rows,rejects,digest=load_records(corpus)
    if manifest['corpus_sha256'] != digest:
        raise ValueError('corpus hash mismatch')
    split=manifest['split_meta']
    tr,va,te,cv,ct=chronological_split(rows,split['validation']['from_s'],split['test']['from_s'])
    if len({r.venue for r in rows})!=1 or any(len(part)!=split[k]['decisions'] for k,part in
          [('train',tr),('validation',va),('test',te)]):
        raise ValueError('split counts or venues disagree')
    if len({r.day for r in te})!=1 or any(datetime.fromtimestamp(r.decision_time,timezone.utc).month!=10 for r in te):
        raise ValueError('only previously seen October proxy')
    frozen_sha=save_frozen(frozen_path,protocol(digest,cv,ct))
    ft,fv,fe=compute(tr),compute(va),compute(te)
    fv=[x for x in fv if confirmed_before(x[0],ct)] # keep censored feature observations as apparently market rows
    rv=[x[0] for x in fv]
    re=[x[0] for x in fe]
    results=[]
    skipped=[]
    total=Counter()
    for name,family,description,threshold,(et,ev,ee),masks in prepared(ft,fv,fe):
        if masks is None:
            skipped.append({'mechanism_id':name,'reason':'insufficient finite training support','n':int(sum(et))})
            continue
        valid=screen(rv,masks[0],ev,SEED,N_CONTROLS)
        test=screen(re,masks[1],ee,SEED,N_CONTROLS)
        row=dict(author='rules',experiment_id='marathon-rules-E-'+name,mechanism_id='E-'+name,
                 family=family,description=description,kind='hypothesis',status='scored',
                 timestamp=datetime.now(timezone.utc).isoformat(),
                 train_n=int(sum(et)),source_sha=digest,priced_n=test['base']['counts']['priced_exits'],
                 matched_strict=test['matched_strict'],prediction_sha=test['selected_mask_sha256'],
                 score_sha=sha256(canon([name,threshold])).hexdigest(),
                 outcome_sha=sha256(canon(test)).hexdigest(),trained_threshold=threshold,
                 validation_pass=passes(valid),test_descriptive_pass=passes(test),
                 validation=valid,test=test)
        results.append(row)
        total.update(scored=1,validation_pass=int(passes(valid)),test_pass=int(passes(test)),
                     both_pass=int(passes(valid) and passes(test)),
                     positive_late_cash=int(test['base']['free_usd']>20.),
                     late_with_signal=int(test['selected']>0),late_with_priced=int(row['priced_n']>0),
                     late_strictly_matched=int(row['matched_strict']))
        if ledger:
            with ledger.open('a') as f:
                f.write(canon(row).decode()+'\n')
    doc=dict(frozen_sha256=frozen_sha,source_sha256=digest,counts=dict(total),skipped=skipped,
             distinct_test_masks=len({r['prediction_sha'] for r in results}),rejected_data=rejects,
             train_size=len(tr),validation_size=len(fv),test_size=len(te),results=results,enable_live=False)
    out.write_bytes(canon(doc)+b'\n')
    print(json.dumps({k:v for k,v in doc.items() if k!='results'},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ledger',type=Path)
    a=p.parse_args()
    evaluate(a.corpus,a.manifest,a.frozen,a.out,a.ledger)

if __name__=='__main__':
    main()
