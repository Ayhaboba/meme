"""Archive sequential shape rules and stale-feature falsifiers (no future inputs)."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from research.marathon_rules.run import canon, passes, save_frozen, screen, SEED
from research.sequence_retrain.run import LOT_USD, chronological_split, confirmed_before, load_records

LAGS=(0,3,6)
Q=.9
N_PATHS=128
MIN_STEPS=5
MIN_TRAIN=50

RULE_GROUPS={
'one-sided accumulation': (
    ('p_positive_cusum','persistent positive innovation after noise allowance'),
    ('p_negative_reset','fading previously accumulated negative CUSUM'),
    ('p_reset_imbalance','more pro-up than pro-down detector resets'),
    ('p_cross_up','new positive warning-state break'),
    ('p_balance_depth','positive-vs-negative CUSUM in comparatively less depleted reserve'),
    ('f_positive_cusum','persistent positive signed volume contributions'),
    ('f_negative_reset','negative signed volume CUSUM has been absorbed'),
    ('joint_cusum','persistent price and cash-flow innovations agree'),
    ('flow_first_warning','flow warning precedes price warning, reducing chase'),
),
'internal regime change': (
    ('price_cp_up','best interior mean-shift is upward and remains recent'),
    ('price_cp_revert','negative interior shift subsequently retraces'),
    ('flow_cp_up','best interior signed volume shift turns positive'),
    ('flow_cp_price_confirm','price confirms the earlier estimated cash-flow change'),
    ('quiet_before_break','low early variance before positive mean change'),
    ('quiet_after_shock','movement settles following a downward episode and price recovers'),
    ('intensity_change','inter-exchange intervals contract across best interior split'),
    ('variance_transition_up','more variance at the best boundary positively aligned'),
    ('variance_transition_down_follow','variance spike on downside then directional reclaim'),
),
'path entropy and motifs': (
    ('ordinal_price_up','order-3 ordinal returns lose complexity while direction turns positive'),
    ('ordinal_flow_up','order-3 ordinal signed flow concentrates while signed flow turns up'),
    ('pattern_agreement','price-rank and flow-rank motifs agree during upward change'),
    ('pattern_surprise','the terminal price motif is rare and ascending'),
    ('flow_pattern_surprise','the terminal cash-flow motif is rare and increasing'),
    ('run_entropy_buy','low signed-flow run-length entropy while terminal cash demand is upward'),
    ('run_entropy_price','low price run-length entropy while last price move is upward'),
    ('signed_transition_advantage','up-to-up vs down-to-down transition asymmetry'),
    ('flow_price_entropy_gap','signed flow is more orderly than rising price path'),
    ('late_direction_surprise','last move disagrees with early entropy-mode direction and is positive'),
),
'hysteresis and recovery': (
    ('price_state_persistence','fraction of late price states positive under a Schmitt deadband'),
    ('price_state_reclaim','after a negative state, holds positive without reverting'),
    ('flow_state_persistence','late cash-sign states remain positive through small reversals'),
    ('flow_state_reclaim','after a negative flow state, durable positive emerges'),
    ('hysteresis_agreement','late price and signed flow hysteresis states jointly positive'),
    ('negative_dwell_release','long prior negative price state followed by a durable positive run'),
    ('depth_hysteresis_confirm','reserve hysteresis state confirms price recovery'),
    ('variance_hysteresis_relu','entry after state recovery with low nuisance movement'),
    ('state_lag_price','flow state turns positive before price recovers'),
    ('low_flip_high_hold','price spends much time positive instead of flipping'),
),
'path irreversibility': (
    ('drawdown_asymmetry','positive innovation has stronger downside reversal than the opposite'),
    ('asymmetry_post_pause','path acceleration after an above-average gap with flow demand'),
    ('impact_loop_open','the signed-flow vs price area ends positive, suggesting persistent imbalance'),
    ('impact_loop_close','positive flow persists as large impact loop closes'),
    ('pressure_before_convex_shape','buy pressure increases before positive local price curvature'),
    ('apparent_noise_reversal','localized sharp decline with increasing cash demand despite price noise'),
    ('liquidity_trough_lag','reserve trough occurs before a delayed price recovery'),
    ('contiguous_time_loss_recovery','positive recuperation occurs after more contiguous downside event seconds'),
    ('mean_recovery_frontload','early recovered price shock plus latest low recent noise'),
    ('flow_relaxation_nonprice','negative flow recovers faster than price, delayed repricing hypothesis'),
),
}
RULES=tuple((name,group,text) for group,items in RULE_GROUPS.items() for name,text in items)

def protocol(digest,cv,ct):
    return {'schema':'meme.marathon.sequential.v2','corpus_sha256':digest,'validation_start':cv,
            'test_start':ct,'lags_s':LAGS,'pricing_contract':'same archive execution and all-account ledger as original',
            'features':'timestamps strictly < decision−lag; occupied seconds only; no outcomes or other tokens',
            'min_occupied':MIN_STEPS,'min_joint_train':MIN_TRAIN,
            'quantile_fit':'each lag independently from common eligible July rows at fixed q=.90; no outcome tune',
            'paired_support':'identical feature-supported rows for full-prefix and 3s/6s stale controls',
            'scope':'reused archive October only; negative lag control is timing contrast, not independent null',
            'controls':N_PATHS,'seed':SEED,'rules':RULES,'registry':'one assertion per named policy; stale runs are checks',
            'reference_sources':['https://doi.org/10.1093/biomet/41.1-2.100','https://doi.org/10.1103/PhysRevLett.88.174102'],
            'registered_after':'after earlier A–E banks, not used to relabel earlier winners'}

def scale(a):
    med=float(np.median(np.abs(a)))
    return max(.001,med)

def cusum(z):
    p=n=0.
    positive=[]; negative=[]
    for a in z:
        p=max(0.,p+float(a)-.5)
        n=max(0.,n-float(a)-.5)
        positive.append(p)
        negative.append(n)
    return np.asarray(positive),np.asarray(negative)

def last_up(x,boundary):
    for i in range(len(x)-1,0,-1):
        if x[i]>=boundary>x[i-1]:
            return i
    return -1

def schmitt(x,lower=-.6,upper=.6):
    state=0
    values=[]
    for a in x:
        if a>=upper:
            state=1
        elif a<=lower:
            state=-1
        values.append(state)
    return np.asarray(values)

def running_state(s):
    k=next((k for k,x in enumerate(reversed(s)) if x!=s[-1]),len(s))
    return k if s[-1]>0 else 0

def ordinal(x):
    return [tuple(np.argsort(x[k:k+3],kind='stable')) if len(set(x[k:k+3]))==3 else None
            for k in range(len(x)-2)]

def entropy(categories,normalizer):
    cc=Counter(c for c in categories if c is not None)
    if not cc:
        return math.nan
    size=sum(cc.values())
    return float(-sum((v/size)*math.log(v/size) for v in cc.values())/normalizer)

def run_entropy(x):
    runs=[]
    signs=np.sign(x)
    prior=signs[0]
    n=0
    for s in signs:
        if s!=prior:
            runs.append(n)
            prior=s;n=0
        n+=1
    runs.append(n)
    return entropy(runs,math.log(max(2,len(signs))))

def rank_change(x, minimum=2):
    if len(x)<2*minimum:
        raise ValueError('insufficient data')
    global_var=float(np.sum((x-np.mean(x))**2))
    choices=[]
    for k in range(minimum,len(x)-minimum+1):
        a,b=x[:k],x[k:]
        loss=float(np.sum((a-np.mean(a))**2)+np.sum((b-np.mean(b))**2))
        choices.append((loss,k))
    loss,k=min(choices)
    a,b=x[:k],x[k:]
    strength=max(0.,global_var-loss)/max(1e-12,global_var)
    return k, float(np.mean(b)-np.mean(a)), float(np.std(a)),float(np.std(b)),strength

def primitives(row,lag):
    t=np.asarray(row.step_times)
    x=np.asarray(row.steps)
    if np.any(t>=row.decision_time) or np.any(t[1:]<=t[:-1]) or x.ndim!=2 or x.shape[1]!=7:
        raise ValueError('noncausal/malformed path')
    k=(t<row.decision_time-lag)&(x[:,6]>.5)
    return t[k],x[k]

def feature_set(r,lag):
    t,x=primitives(r,lag)
    if len(x)<MIN_STEPS:
        return {},float(np.expm1(x[-1,5])) if len(x) else None
    d=np.expm1(x[:,5])
    return_seq=np.diff(x[:,4])
    g=np.diff(t)
    dr=return_seq/g
    z=dr/scale(dr)
    vol=np.expm1(x[:,1])
    sf=(2*x[:,2]-1)*vol
    f=sf[1:]/scale(sf[1:])
    rc=dr[-1]
    gp=float(np.median(g))
    dp=np.diff(d)
    zz=dp/scale(dp)
    ph,pl=cusum(z)
    fh,fl=cusum(f)
    pc,fc=last_up(ph,1.5),last_up(fh,1.5)
    pr,pm,pva,pvb,peak=rank_change(z)
    fr,fm,fva,fvb,fpeak=rank_change(f)
    gc,gm,gva,gvb,gpeak=rank_change(g.astype(float))
    price_state=schmitt(z); flow_state=schmitt(f); reserve_state=schmitt(zz)
    price_final=running_state(price_state); flow_final=running_state(flow_state)
    po,fo=ordinal(z),ordinal(f)
    hp,hf=entropy(po,math.log(6.)),entropy(fo,math.log(6.))
    same_pairs=[(a,b) for a,b in zip(po,fo,strict=True) if a is not None and b is not None]
    lastp,lastf=po[-1],fo[-1]
    sgn=np.sign(dr)
    earlier_flatness=math.exp(-pva)
    after_quiet=math.exp(-pvb)
    sample_pos=float(max(0.,np.mean(z[pr:])))
    sample_recover=max(0.,float(z[-1]-np.min(z[pr:])))
    trend_up=float(max(0.,np.mean(z)))
    flow_up=float(max(0.,np.mean(f)))
    lp=min(len(z)-1,max(0,int(np.argmin(z))))
    lf=min(len(f)-1,max(0,int(np.argmin(f))))
    dp_trough=int(np.argmin(d))
    price_trough=int(np.argmin(x[:,4]))
    positive_flags=(price_state==1)
    negative_flags=(price_state==-1)
    reversals=float(np.sum(np.sign(z[:-1])*np.sign(z[1:])<0))
    cpad=max(.001,pvb)
    def rare(patterns,last):
        if last is None:
            return math.nan
        return float(-math.log((1+sum(a==last for a in patterns[:-1]))/(7+len(patterns)-1)))
    def loop_area(i,j):
        i=np.r_[0.,np.cumsum(i)]
        j=np.r_[0.,np.cumsum(j)]
        return float(np.sum(i[:-1]*j[1:]-i[1:]*j[:-1]))/(len(i)-1)
    return dict(
      p_positive_cusum=ph[-1],p_negative_reset=np.max(pl)-pl[-1],
      p_reset_imbalance=np.sum((pl[1:]==0)&(pl[:-1]>0))-np.sum((ph[1:]==0)&(ph[:-1]>0)),
      p_cross_up=float(pc)/len(z) if pc>=0 else 0.,
      p_balance_depth=float((ph[-1]-pl[-1])*math.log1p(d[-1])),
      f_positive_cusum=fh[-1],f_negative_reset=np.max(fl)-fl[-1],
      joint_cusum=min(ph[-1],fh[-1]),
      flow_first_warning=max(0,pc-fc)*min(ph[-1],fh[-1]) if pc>=0 and fc>=0 else 0.,
      price_cp_up=pm*peak*(pr/len(z)),
      price_cp_revert=max(0.,-pm)*sample_recover*peak,
      flow_cp_up=fm*fpeak*(fr/len(f)),
      flow_cp_price_confirm=max(0.,fm)*max(0.,float(np.mean(z[fr:])))*fpeak,
      quiet_before_break=sample_pos*peak*earlier_flatness,
      quiet_after_shock=max(0.,-float(np.min(z)))*sample_recover*after_quiet,
      intensity_change=-gm*gpeak,
      variance_transition_up=max(0.,pvb-pva)*sample_pos,
      variance_transition_down_follow=max(0.,pvb-pva)*max(0.,-pm)*sample_recover,
      ordinal_price_up=(1-hp)*trend_up,
      ordinal_flow_up=(1-hf)*flow_up,
      pattern_agreement=float(np.mean([a==b for a,b in same_pairs]))*trend_up if same_pairs else math.nan,
      pattern_surprise=rare(po,lastp) if lastp==(0,1,2) else (0. if lastp is not None else math.nan),
      flow_pattern_surprise=rare(fo,lastf) if lastf==(0,1,2) else (0. if lastf is not None else math.nan),
      run_entropy_buy=(1-run_entropy(f))*max(0.,f[-1]),
      run_entropy_price=(1-run_entropy(z))*max(0.,z[-1]),
      signed_transition_advantage=float(np.mean((sgn[:-1]==1)&(sgn[1:]==1))-np.mean((sgn[:-1]==-1)&(sgn[1:]==-1))),
      flow_price_entropy_gap=(hp-hf)*trend_up,
      late_direction_surprise=max(0.,z[-1])*max(0.,-float(np.median(z[:-1]))),
      price_state_persistence=np.mean(price_state[len(z)//2:]==1),
      price_state_reclaim=price_final if any(negative_flags[:-1]) else 0.,
      flow_state_persistence=np.mean(flow_state[len(f)//2:]==1),
      flow_state_reclaim=flow_final if any(flow_state[:-1]<0) else 0.,
      hysteresis_agreement=np.mean((price_state==1)&(flow_state==1)),
      negative_dwell_release=np.mean(negative_flags)*price_final,
      depth_hysteresis_confirm=np.mean((reserve_state==1)&(price_state==1)),
      variance_hysteresis_relu=price_final/(1+cpad),
      state_lag_price=max(0,flow_final-price_final)*float(price_state[-1]*flow_state[-1]>0)*(price_state[-1]>0),
      low_flip_high_hold=float(np.mean(positive_flags)/(1+reversals)),
      drawdown_asymmetry=float(np.mean(np.maximum(-z[:-1],0)*np.maximum(z[1:],0))-np.mean(np.maximum(z[:-1],0)*np.maximum(-z[1:],0))),
      asymmetry_post_pause=float(np.sum(np.maximum(g-gp,0)*np.maximum(z,0)*np.maximum(f,0))),
      impact_loop_open=loop_area(f,z),
      impact_loop_close=flow_up/(1+abs(loop_area(f,z))),
      pressure_before_convex_shape=float(np.sum(np.maximum(f[:-1],0)*np.maximum(np.diff(z),0))),
      apparent_noise_reversal=max(0.,flow_up)*max(0.,-min(z))*max(0.,rc),
      liquidity_trough_lag=abs(price_trough-dp_trough)*max(0.,float(x[-1,4]-x[price_trough,4])) if dp_trough<price_trough else 0.,
      contiguous_time_loss_recovery=float(np.sum(g*negative_flags))*price_final,
      mean_recovery_frontload=max(0.,z[-1]-z[lp])*max(0.,1-lp/len(z))*after_quiet,
      flow_relaxation_nonprice=(max(0.,f[-1]-f[lf])/max(1,len(f)-lf))-(max(0.,z[-1]-z[lp])/max(1,len(z)-lp)),
    ),float(d[-1])

def pack(rows):
    names=[r[0] for r in RULES]
    ring=[]
    depth=[]
    for r in rows:
        a,d=zip(*(feature_set(r,lag) for lag in LAGS))
        ring.append([[j.get(k,math.nan) for k in names] for j in a])
        depth.append(replace(r,depth_sol=d[0]))
    return np.asarray(ring,dtype=float),depth

def evaluate(corpus,m_path,p_path,out,ledger):
    m=json.loads(m_path.read_bytes())
    if m.get('fresh_holdout') is not False or m.get('tier')!='archive_proxy' or m['execution']['size_usd']!=LOT_USD:
        raise ValueError('requires reused archive and fixed lot')
    rows,rejects,digest=load_records(corpus)
    if digest!=m['corpus_sha256'] or len({r.venue for r in rows})!=1:
        raise ValueError('manifest or venue mismatch')
    split=m['split_meta']
    tr,va,te,cv,ct=chronological_split(rows,split['validation']['from_s'],split['test']['from_s'])
    if any(len(part)!=split[k]['decisions'] for k,part in [('train',tr),('validation',va),('test',te)]) or len({r.day for r in te})!=1 or any(datetime.fromtimestamp(r.decision_time,timezone.utc).month!=10 for r in te):
        raise ValueError('only overlapping one-date October proxy admitted')
    psha=save_frozen(p_path,protocol(digest,cv,ct))
    va=[r for r in va if confirmed_before(r,ct)]
    (train,_),(valid,rv),(test,rt)=map(pack,(tr,va,te))
    counts=Counter()
    records=[]; skipped=[]
    for j,(name,family,description) in enumerate(RULES):
        a,b,c=(z[:,:,j] for z in (train,valid,test))
        ta,tv,tt=(np.isfinite(z).all(1) for z in (a,b,c))
        if ta.sum()<MIN_TRAIN:
            skipped.append({'mechanism_id':name,'support_training':int(ta.sum()),'reason':'joint archive feature support insufficient'})
            continue
        quant=np.quantile(a[ta],Q,axis=0)
        validation=screen(rv,(b[:,0]>quant[0])&tv,tv,SEED,N_PATHS)
        by_lag={str(lag):screen(rt,(c[:,i]>quant[i])&tt,tt,SEED,N_PATHS) for i,lag in enumerate(LAGS)}
        test0=by_lag['0']
        sharper=all(test0['base']['free_usd']>by_lag[str(i)]['base']['free_usd'] for i in LAGS[1:])
        rec=dict(author='rules',experiment_id='marathon-rules-F-'+name,mechanism_id='F-'+name,
                 family=family,description=description,kind='hypothesis',status='scored',
                 timestamp=datetime.now(timezone.utc).isoformat(),
                 train_n=int(sum(ta)),source_sha=digest,priced_n=test0['base']['counts']['priced_exits'],
                 matched_strict=test0['matched_strict'],prediction_sha=test0['selected_mask_sha256'],
                 score_sha=sha256(canon([name,quant.tolist()])).hexdigest(),
                 outcome_sha=sha256(canon(test0)).hexdigest(),thresholds=quant.tolist(),
                 validation_pass=passes(validation),test_descriptive_pass=passes(test0),
                 validation=validation,test=test0,stale_control_diagnostics={k:v for k,v in by_lag.items() if k!='0'},
                 late_beats_both_stale_free_usd=sharper)
        counts.update(scored=1,validation_pass=int(passes(validation)),test_pass=int(passes(test0)),
                      both_pass=int(passes(validation) and passes(test0)),
                      positive_late_cash=int(test0['base']['free_usd']>20.),
                      late_with_signal=int(test0['selected']>0),late_with_priced=int(rec['priced_n']>0),
                      late_strictly_matched=int(rec['matched_strict']),beats_stale=int(sharper),
                      pricing_checks=2)
        records.append(rec)
        if ledger:
            with ledger.open('a') as f:
                f.write(canon(rec).decode()+'\n')
    doc=dict(frozen_sha256=psha,source_sha256=digest,counts=dict(counts),skipped=skipped,
             distinct_test_masks=len({r['prediction_sha'] for r in records}),rejected_data=rejects,
             train_size=len(tr),validation_size=len(rv),test_size=len(rt),results=records,enable_live=False)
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
