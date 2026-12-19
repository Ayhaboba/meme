"""Predeclared, past-only archive-proxy rule bank."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import math

import numpy as np

from research.sequence_retrain.run import (
    load_records, chronological_split, confirmed_before, run_account, control,
    INITIAL_USD, LOT_USD, STRESS_EXTRA_FRAC,
)

SCHEMA = 'meme.marathon-rule-bank.v1'
WIDTH = 7
SEED = 716409
TAILS = (.70, .80, .90, .95, .98)
INTERACTION_TAILS = (.72, .82, .91, .96, .985)
STRATA = 'archive tier, venue, hour UTC, depth at last occupied strictly prior second, prior trade count'
LIMITATIONS = ['reused October, not independent validation', 'event time is not knowledge time',
               'opportunity trigger from archive cutoff remains proxy', 'scenario costs not live fees',
               'one late October date, no credible day-block CI']

# One entry per scored directional assertion; labels identify correlated mechanism families.
BANK = (
    ('ret_recent','price continuation','recent log price increase continues','r_last'),
    ('ret_full','price continuation','price rise across observed lookback continues','r_full'),
    ('ret_late_accel','price continuation','later price speed outruns earlier price speed','accel'),
    ('trend_fit','price continuation','price rise with sustained time slope','slope'),
    ('ret_recent_fade','price reversal','fade the most recent drop','fade'),
    ('drawdown_fade','price reversal','larger retreat from trailing high mean reverts','drawdown'),
    ('low_reclaim','price reversal','rebound off trailing low continues','low_reclaim'),
    ('price_stability','price stability','lower per-second realized move magnitude signals healthier exit conditions','stability'),
    ('upside_semivar','price stability','upside vs downside variation is more informative than net return','semivar'),
    ('return_efficiency','price stability','directionally clean increase without path noise continues','efficiency'),
    ('flow_persistent','signed flow','volume-weighted buying pressure persists','flow'),
    ('flow_late','signed flow','last active seconds buying pressure persists','flow_tail'),
    ('flow_accel','signed flow','buyer cash pressure strengthening relative to earlier active seconds','flow_accel'),
    ('flow_imbalance_depth','liquidity-normalized flow','signed cash relative to virtual reserve persists','depth_flow'),
    ('flow_low_impact','liquidity-normalized flow','buy pressure not yet reflected in price may persist','absorption'),
    ('volume_expand','participation','late dollar-rate acceleration can foreshadow follow-through','volume_growth'),
    ('count_expand','participation','late message count-rate acceleration can foreshadow follow-through','count_growth'),
    ('activity_continuity','participation','densely occupied seconds give healthier market continuity','occupied'),
    ('activity_fresh','freshness','fresh recent exchange reduces exit availability risk','fresh'),
    ('activity_no_gaps','freshness','lack of long empty intervals reduces exit availability risk','gap'),
    ('breadth_total','buyer distribution','buyer-seconds count approximates wider demand (not unique wallets)','breadth'),
    ('breadth_diffuse','buyer distribution','less SOL per buyer-second implies diffuse demand','diffusion'),
    ('depth_strength','reserve regime','deeper virtual reserve supports robust continuation','depth'),
    ('depth_buildup','reserve regime','recent virtual reserve rise reflects persistent inflow','depth_change'),
)

# Separate interaction hypotheses; exact pairings declared before either batch scores.
INTERACTIONS = (
    ('trend_plus_flow','confirmation','r_full','flow'),
    ('trend_plus_volume','confirmation','slope','volume_growth'),
    ('trend_plus_count','confirmation','r_last','count_growth'),
    ('trend_plus_breadth','confirmation','r_full','breadth'),
    ('accel_plus_flow','confirmation','accel','flow_tail'),
    ('trend_plus_reserve','confirmation','slope','depth_change'),
    ('reversal_plus_flow','shock recovery','fade','flow_accel'),
    ('drawdown_plus_reclaim','shock recovery','drawdown','low_reclaim'),
    ('drawdown_plus_breadth','shock recovery','drawdown','diffusion'),
    ('fade_plus_fresh','shock recovery','fade','fresh'),
    ('fade_plus_depth','shock recovery','fade','depth'),
    ('reclaim_plus_stability','shock recovery','low_reclaim','stability'),
    ('flow_norm_plus_low_impact','liquidity confirmation','depth_flow','absorption'),
    ('flow_plus_depth','liquidity confirmation','flow','depth'),
    ('flow_plus_stability','liquidity confirmation','flow_tail','stability'),
    ('volume_plus_reserve','liquidity confirmation','volume_growth','depth_change'),
    ('count_plus_fresh','continuous participation','count_growth','fresh'),
    ('breadth_plus_no_gap','continuous participation','breadth','gap'),
    ('breadth_plus_flow_accel','continuous participation','breadth','flow_accel'),
    ('diffusion_plus_reserve','continuous participation','diffusion','depth_change'),
    ('efficient_plus_fresh','robust price trend','efficiency','fresh'),
    ('efficient_plus_breadth','robust price trend','efficiency','diffusion'),
    ('semivar_plus_flow','robust price trend','semivar','flow'),
    ('semivar_plus_continuity','robust price trend','semivar','occupied'),
)

def primitive_features(r):
    s = np.asarray(r.steps, dtype=float)
    t = np.asarray(r.step_times)
    if s.ndim != 2 or s.shape[1] != WIDTH or len(t) != len(s) or np.any(t >= r.decision_time):
        raise ValueError('bad or noncausal steps')
    if np.any(~np.isfinite(s)) or np.any(t[1:] <= t[:-1]) or np.any((s[:,6] != 0)&(s[:,6] != 1)):
        raise ValueError('unordered or malformed steps')
    occ = s[:,6] > .5
    i = np.flatnonzero(occ)
    if len(i) < 2:
        return {}, None
    t, x = t[i], s[i]
    if np.any(x[:,[0,1,3,5]]<0) or np.any(x[:,2]<0) or np.any(x[:,2]>1):
        raise ValueError('invalid market features')
    n, v, b, d = (np.expm1(x[:,j]) for j in (0,1,3,5))
    p = x[:,4]
    fl = v*(2*x[:,2]-1)
    ret = np.diff(p)
    elapsed = np.diff(t)
    span=max(1,int(t[-1]-t[0]))
    k = len(i)//2
    dt=np.maximum(1,t-t[0])
    c=t-np.mean(t)
    delta=p[-1]-p[0]
    prior_v = sum(v[:k])/max(1,int(t[k]-t[0]))
    tail_v = sum(v[k:])/max(1,int(t[-1]-t[k]+1))
    prior_n = sum(n[:k])/max(1,int(t[k]-t[0]))
    tail_n = sum(n[k:])/max(1,int(t[-1]-t[k]+1))
    r_last = ret[-1]/elapsed[-1]
    flow=sum(fl)/max(1e-12,sum(v))
    tail_flow=sum(fl[k:])/max(1e-12,sum(v[k:]))
    flow_accel=tail_flow-sum(fl[:k])/max(1e-12,sum(v[:k]))
    early_speed=(p[k]-p[0])/dt[k]
    recent_speed=(p[-1]-p[k])/max(1,int(t[-1]-t[k]))
    longest_gap=int(max([*elapsed, r.decision_time-t[-1]]))
    return dict(
        r_last=r_last,r_full=delta,accel=(recent_speed-early_speed) if len(i)>=3 else math.nan,
        slope=float(c @ p/(c @ c)),fade=-r_last,drawdown=max(p)-p[-1],low_reclaim=p[-1]-min(p),
        stability=-math.sqrt(float(sum(ret**2/elapsed))/span),
        semivar=float(sum(np.sign(ret)*ret**2/elapsed))/span,
        efficiency=delta/max(1e-12,sum(abs(ret))),flow=flow,flow_tail=tail_flow,flow_accel=flow_accel,
        depth_flow=float(np.sum(fl/np.maximum(d,1e-12))),absorption=flow-abs(delta),
        volume_growth=math.log1p(tail_v)-math.log1p(prior_v),
        count_growth=math.log1p(tail_n)-math.log1p(prior_n),
        occupied=len(i)/len(s),fresh=-int(r.decision_time-t[-1]),gap=-longest_gap,
        breadth=math.log1p(sum(b)),diffusion=-math.log1p(max(0.,sum(v))/max(1.,sum(b))),
        depth=d[-1],depth_change=d[-1]-d[0],
    ),float(d[-1])

def frozen_protocol(corpus_sha, valid_start, test_start):
    return {'schema':SCHEMA,'corpus_sha256':corpus_sha,'train_valid_second':valid_start,
            'valid_test_second':test_start,'bank_A':BANK,'bank_B':INTERACTIONS,'quantiles_A':TAILS,
            'quantiles_B':INTERACTION_TAILS,'seed':SEED,'controls':128,
            'allowed_holdout':False,'trade_cash_usd':INITIAL_USD,'lot_usd':LOT_USD,
            'adverse_extra_return_discount':STRESS_EXTRA_FRAC,'strata':STRATA,
            'fit':'all strictly earlier training feature rows; no outcomes for thresholds',
            'active_rule':'strictly greater than train quantile; B min train percentile of two signals',
            'selection':'both base and stress beat WAIT and matched median on pretest validation; without best positive priced fill >0; >= 3 priced exits and strictly matched alternative',
            'limitations':LIMITATIONS}

def canon(x):
    return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def save_frozen(path, protocol):
    blob=canon(protocol)
    if path.exists() and path.read_bytes().strip() != blob:
        raise ValueError('frozen protocol differs')
    if not path.exists():
        with path.open('xb') as f:
            f.write(blob+b'\n')
    return sha256(blob).hexdigest()

def percentile(x, template):
    sortedx=np.sort(template[np.isfinite(template)])
    if len(sortedx)==0:
        return np.full_like(x,math.nan)
    p=np.asarray(np.searchsorted(sortedx,x,side='right')/len(sortedx),dtype=float)
    p[~np.isfinite(x)]=np.nan
    return p

def fit_matrix(partitions):
    order=[x[3] for x in BANK]
    chunks=[]
    for rr in partitions:
        local=[]; matrix=[]
        for r in rr:
            ff,d=primitive_features(r)
            matrix.append([ff.get(name,math.nan) for name in order])
            local.append(replace(r,depth_sol=d))
        chunks.append((local,np.asarray(matrix,dtype=float)))
    return {f:i for i,f in enumerate(order)},chunks

def digest_mask(m):
    return sha256(np.packbits(m).tobytes()).hexdigest()

def prediction(part,bounds,idx,bank):
    if bank=='A':
        for name,family,description,f in BANK:
            c=idx[f]; x=part[0][:,c]
            for q in TAILS:
                if not np.any(np.isfinite(x)):
                    raise ValueError('empty training feature: '+f)
                threshold=float(np.nanquantile(x,q))
                yield name,family,description,q,threshold,[(z[:,c]>threshold) for z in part[1:]],[(np.isfinite(z[:,c])) for z in part[1:]]
    elif bank=='B':
        for name,family,a,b in INTERACTIONS:
            ia,ib=idx[a],idx[b]
            vv=[np.minimum(percentile(z[:,ia],part[0][:,ia]),percentile(z[:,ib],part[0][:,ib])) for z in part]
            for q in INTERACTION_TAILS:
                threshold=float(np.nanquantile(vv[0],q))
                yield name,family,a+' + '+b,q,threshold,[(z>threshold) for z in vv[1:]],[(np.isfinite(z)) for z in vv[1:]]

def screen(rows, mask, available, seed, n_paths):
    rr=[r for r,use in zip(rows,available,strict=True) if use]
    sel={r.id for r,chosen in zip(rows,mask,strict=True) if chosen}
    base=run_account(rr,sel)
    adverse=run_account(rr,sel,STRESS_EXTRA_FRAC)
    # Subtract biggest positive settlement from accounting stress; not a new portfolio replay.
    for a in (base,adverse):
        a['free_net_without_best_priced_contribution']=a['free_usd']-INITIAL_USD-max(
            0.,a['priced_pnl_usd']-a['without_best_priced_pnl_usd'])
    random_result=control(rr,sel,n_paths,seed) if sel else None
    support=bool(random_result and random_result['alternative_rows'] and random_result['strata_with_no_alternative']==0)
    return {'base':base,'adverse':adverse,'matched_random':random_result,'matched_strict':support,
            'eligible_rows':len(rr),'selected':len(sel),'selected_mask_sha256':digest_mask(mask)}

def passes(result):
    b,a=result['base'],result['adverse']
    return bool(result['matched_strict'] and b['counts']['priced_exits']>=3
                and all(v['free_usd']>INITIAL_USD and v['free_usd']>result['matched_random'][k]['free_usd_median']
                        and v['free_net_without_best_priced_contribution']>0
                        for k,v in (('base',b),('adverse',a))))

def evaluate(args):
    manifest=json.loads(args.manifest.read_text())
    if manifest.get('fresh_holdout') is not False or manifest.get('tier')!='archive_proxy':
        raise ValueError('only known reused archive proxy allowed')
    if manifest['execution']['size_usd']!=LOT_USD:
        raise ValueError('size mismatch')
    rows,rejects,digest=load_records(args.corpus)
    if manifest['corpus_sha256'] != digest:
        raise ValueError('corpus hash mismatch')
    split=manifest['split_meta']
    tr,va,te,cv,ct=chronological_split(rows,split['validation']['from_s'],split['test']['from_s'])
    if len({r.venue for r in rows})!=1:
        raise ValueError('do not pool venues')
    if any(len(part)!=split[k]['decisions'] for k,part in [('train',tr),('validation',va),('test',te)]):
        raise ValueError('split counts mismatch')
    if len(set(r.day for r in te)) != 1 or any(datetime.fromtimestamp(r.decision_time,timezone.utc).month!=10 for r in te):
        raise ValueError('only frozen one-date October proxy in this protocol')
    if args.bank in ('C','D'):
        from .extensions import protocol_ext, features_ext, predictions_ext
        protocol=protocol_ext(frozen_protocol(digest,cv,ct),args.bank)
    else:
        protocol=frozen_protocol(digest,cv,ct)
    sha=save_frozen(args.frozen,protocol)
    matured=[r for r in va if confirmed_before(r,ct)]
    idx, ps = (features_ext([tr,matured,te],args.bank) if args.bank in ('C','D') else fit_matrix([tr,matured,te]))
    (rt,x),(rv,v),(re,z)=ps
    methods=predictions_ext([x,v,z],idx,args.bank) if args.bank in ('C','D') else prediction([x,v,z],None,idx,args.bank)
    results=[]; errors=[]; totals=Counter()
    for name,family,description,q,th,(mv,mt),(av,at) in methods:
        identifier=f'marathon-rules-{args.bank}-{name}-{q:.3f}'
        try:
            valid=screen(rv,mv,av,SEED,protocol['controls'])
            candidate=screen(re,mt,at,SEED,protocol['controls'])
        except (ValueError,TypeError) as err:
            errors.append({'experiment_id':identifier,'error':str(err)})
            continue
        row=dict(author='rules',experiment_id=identifier,mechanism_id=f'{args.bank}-{name}',family=family,
                 kind='hypothesis' if args.bank in ('C','D') or q==(.90 if args.bank=='A' else .91) else 'parameter_variant',
                 status='scored',timestamp=datetime.now(timezone.utc).isoformat(),
                 source_sha=digest,priced_n=candidate['base']['counts']['priced_exits'],
                 matched_strict=candidate['matched_strict'],prediction_sha=candidate['selected_mask_sha256'],
                 score_sha=sha256(canon([name,q,th])).hexdigest(),
                 outcome_sha=sha256(canon(candidate)).hexdigest(),
                 description=description,training_quantile=q,trained_threshold=th,
                 validation_pass=passes(valid),test_descriptive_pass=passes(candidate),
                 support_both=valid['matched_strict'] and candidate['matched_strict'],
                 validation=valid,test=candidate)
        results.append(row)
        totals['scored']+=1
        totals['validation_pass']+=row['validation_pass']
        totals['test_descriptive_pass']+=row['test_descriptive_pass']
        totals['both_pass']+=row['validation_pass'] and row['test_descriptive_pass']
        totals['positive_test_cash']+=candidate['base']['free_usd']>INITIAL_USD
        totals['test_plus_with_no_lock']+=candidate['base']['free_usd']>INITIAL_USD and candidate['base']['locked_principal_usd']==0
        totals['test_with_signal']+=candidate['selected']>0
        totals['test_with_closed']+=row['priced_n']>0
        if args.ledger:
            with args.ledger.open('a') as f:
                f.write(canon(row).decode()+'\n')
    output={'schema':SCHEMA,'bank':args.bank,'frozen_sha256':sha,'corpus_sha256':digest,
            'train':len(rt),'validation_matured':len(rv),'test':len(re),'data_rejects':rejects,
            'counts':dict(totals),'distinct_feature_assertions':len({r['mechanism_id'] for r in results}),
            'mechanism_groups':sorted({r['family'] for r in results}),
            'distinct_test_signal_masks':len({r['prediction_sha'] for r in results}),
            'errors':errors,'results':results,'enable_live':False,'limitations':LIMITATIONS}
    args.out.write_bytes(canon(output)+b'\n')
    print(json.dumps({k:v for k,v in output.items() if k!='results'},ensure_ascii=False,indent=2))
    return int(bool(errors))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ledger',type=Path)
    p.add_argument('--bank',choices=('A','B','C','D'),required=True)
    return evaluate(p.parse_args())

if __name__=='__main__':
    raise SystemExit(main())
