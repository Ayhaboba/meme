"""Aggregate participant breadth on a pinned archive, never actor identities."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
from heapq import merge
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from research.marathon_rules.run import canon, passes, save_frozen, screen, SEED
from research.sequence_retrain.data import COHORTS, LOOKBACK, PIN, read_member, sha
from research.sequence_retrain.run import LOT_USD, chronological_split, confirmed_before, load_records

WINDOW_S=600
Q=.90
MIN_FUNDED_ACTORS=3
MIN_ACTOR_COVERAGE=.75
MIN_TRAIN=100
N_PATHS=128

RULES={
'breadth and concentration': (
  ('buy_hhi_inverse','buy notional is not dominated by a small share of participant identifiers'),
  ('sell_hhi_inverse','selling notional is distributed rather than concentrated'),
  ('all_hhi_inverse','aggregate volume concentration is lower across actors'),
  ('count_share_diffuse','print count is dispersed instead of repeated rapid-fire by one actor'),
  ('cash_count_divergence','broad buyer headcount accompanies larger-notional concentration'),
  ('buyer_sell_entropy_spread','buyer-notional entropy exceeds seller entropy'),
  ('buy_top_share_guard','no dominant buy-notional actor even when broad cohorts vary in size'),
  ('sell_top_volume_guard','low volume share from largest net seller'),
  ('weighted_whale_skew_reversal','small buyer tickets persist against heavy actor sell mass'),
  ('median_buy_ticket_guard','median participant buy size remains high after ignoring largest actor'),
),
'actor-adjusted signed flow': (
  ('breadth_signed','more net buyers than sellers, not merely more buy prints'),
  ('median_actor_flow','typical normalized per-actor volume pressure is positive'),
  ('equal_actor_signed','average participant direction is positive regardless of traded amount'),
  ('flow_without_largest_buyer','buy pressure stays positive excluding largest buying actor'),
  ('flow_without_two_biggest_traders','direction persists after removing the two largest total volume actors'),
  ('flow_no_bilateral_actors','direction persists among displayed one-sided participants'),
  ('buy_outside_whale','pressure away from the single largest overall participant'),
  ('net_signed_concentration','positive signed net notional shared across enough contributors'),
  ('independent_small_flow','smaller-than-median total notional participants lean positive'),
  ('pressure_liquidity_cohort','net buyer breadth persists after normalizing buy pressures by reserve'),
),
'within-tape recurrence and churn': (
  ('new_buy_last_window','late previously absent buyers arrive rather than recycled actor IDs'),
  ('retained_buy_growth','early actor buyers persist with more late volume'),
  ('buy_shares_early_late_drift','late buying becomes more diversified relative to earlier actor shares'),
  ('churn_low_positive_build','early positive group retained without circular two-sided notional'),
  ('switch_seller_to_buyer','early seller identifiers disproportionately buy late'),
  ('switch_away_from_churn','bilateral early identifiers cease flipping direction and produce late net demand'),
  ('buy_final_concentration_break','later short range weakens an earlier dominant buyer spike'),
  ('single_actor_fade','early concentrated buy eventually accompanied by later independent new actors'),
  ('repeat_small_print_guard','buy counts from repeatedly printing low notional actors are discounted'),
  ('recent_sell_reabsorb','earlier sell-only actor heavy outflows then broad fresh buyer action'),
),
'earlier window cross-mint cohort': (
  ('repeat_buy_distributed','actors observed previously on other mints participate broadly on current buy side'),
  ('unused_buy_dominance','actors not observed in the earlier finite peer window carry buying pressure'),
  ('repeat_vs_first_net','observed returning actors buy relatively more than unseen actors'),
  ('first_vs_repeat_net','unseen actors buy relatively more than previously observed ones'),
  ('prior_cross_mint_activity_fade','lower prior cross-token breadth per active participant reduces crowded buying'),
  ('prior_cross_mint_activity_confirm','broad prior cross-mint activity accompanies current demand'),
  ('diverse_prior_actor_cohort','distribution of prior observed distinct mints across participating buyers is broad'),
  ('positive_old_other_ratio','buyer-weighted prior independent-mint participation ratio beats seller-weighted ratio'),
  ('recurrence_unconcentrated','recurring buyer notional is not monopolized by one actor'),
  ('new_old_agreement','both recently observed and not-observed cohorts have positive signed flow'),
),
'coordinated timing without identity claims': (
  ('buy_spacing_capacity','different buy identifiers arrive over a wider span rather than one event second'),
  ('few_outsize_clock_spikes','low fraction of buy volume in busiest unique-buyer second'),
  ('serial_new_visit','new displayed buying IDs emerge in many distinct seconds'),
  ('sell_clock_impulse_fade','sell-identifier burst in one earlier second followed by new independent demand'),
  ('distributed_last_buy_timing','late buy volume spread thinly across both actor and second'),
  ('clock_actor_alignment','participant breadth rises with volume outside dominant sell second'),
  ('buy_repeat_outside_dense_second','repeats are distributed over time rather than clustered within one ambiguous second'),
  ('flow_fresh_dual_guard','latest occupied second contains diversified signed flow after less concentrated older interval'),
  ('asymmetric_buy_restraint','large seller-in-one-second impact comes with diversified fractional buy volume'),
  ('timed_first_sell_reversal','earliest seller-rich second followed by relatively broad buyer seconds'),
),
'cycle and denominator diagnostics': (
  ('participation_balance','buy participants outweigh sell and strictly bilateral actors'),
  ('gross_net_gap_small','raw traded volume is not mostly internally offset at actor grouping level'),
  ('buy_net_retention','buy cash remains net buy after each actor netting both sides'),
  ('seller_net_retention_fade','actor-net seller notional erased by later offsetting buys'),
  ('beneficial_buy_skew','buy notional at equally counted actors is not extremely right-skewed'),
  ('least_repeated_first_mask','participation of actors with only one observed buy improves sell-adjusted breadth'),
  ('volume_direction_entropy','buy/sell separation after actor netting is directionally clean'),
  ('buy_sell_imbalance_capped','capping each actor to median registered cash leaves positive flow'),
  ('price_agent_support_ratio','price rise is accompanied by normalized signed breadth rather than marginal price alone'),
  ('rate_with_coverage','widespread observed participant activity persists after applying identity coverage fraction'),
),
}
RULE_LIST=tuple((name,group,text) for group,v in RULES.items() for name,text in v)

def protocol(digest,cv,ct):
    return {'schema':'meme.marathon.actor-breadth.v2','corpus_sha256':digest,'archive_sha256':PIN,
            'validation_start':cv,'test_start':ct,'window_recency_s':WINDOW_S,'feature_lookback_s':LOOKBACK,
            'min_actor_count':MIN_FUNDED_ACTORS,'min_actor_coverage':MIN_ACTOR_COVERAGE,'min_training_finite':MIN_TRAIN,
            'quantity':'archive SOL tag assumed; not proof of quote asset',
            'identifiers':'within-run ephemeral equality keys, one archive member at a time; no IDs in outputs',
            'chronology':'strictly earlier event seconds, actor recurrence only in other mints before current feature window',
            'rule_threshold_q':Q,'seed':SEED,'controls':N_PATHS,'rules':RULE_LIST,
            'cohort':'core 17,805 decisions, not augmented due no matching actor source in this run',
            'holdout':'reused single October development date only; August untouched',
            'status':'after earlier banks; independently frozen before own outcomes; no live enable'}

def div(a,b): return float(a/max(1e-12,b))
def hhi(a):
    s=sum(a)
    return sum((x/s)**2 for x in a) if s else math.nan

def ent(a):
    a=[x for x in a if x>0]
    s=sum(a)
    return -sum((x/s)*math.log(x/s) for x in a)/math.log(max(2,len(a))) if s else math.nan

def dominant(a): return div(max(a,default=0),sum(a))

def matched_window(tape,t):
    # Captures [t-LOOKBACK+1,t), whereas original cohort trigger also used t.
    a=bisect_left(tape,(t-LOOKBACK+1,))
    b=bisect_left(tape,(t,))
    return tape[a:b]

def features(tape,t,history,prefix_start):
    if not tape:
        return {},None
    if any(item[0] < prefix_start or item[0] >= t for item in tape):
        raise ValueError('actor feature sees a non-causal archive event')
    coverage=div(sum(bool(r[1]) for r in tape),len(tape))
    last_second=max(row[0] for row in tape)
    first_second=min(row[0] for row in tape)
    d=float(np.median([row[4] for row in tape if row[0]==last_second]))
    # Match depth from the corresponding strict-prior Row elsewhere; return tie-invariant median for diagnostics.
    if coverage<MIN_ACTOR_COVERAGE:
        return {},d
    data=[r for r in tape if r[1]]
    A=defaultdict(lambda:[0.,0.,0.,0.])
    early=defaultdict(lambda:[0.,0.])
    late=defaultdict(lambda:[0.,0.])
    buys_by_time=defaultdict(lambda:defaultdict(float))
    sell_by_time=defaultdict(lambda:defaultdict(float))
    buyer_times=defaultdict(set)
    first_time={}
    for sec,k,b,v,*_ in data:
        i=0 if b else 1
        A[k][i]+=v; A[k][2+i]+=1
        half=early if sec<t-7 else late
        half[k][i]+=v
        first_time[k]=min(sec,first_time.get(k,sec))
        bytime=buys_by_time if b else sell_by_time
        bytime[sec][k]+=v
        if b:
            buyer_times[k].add(sec)
    if len(A)<MIN_FUNDED_ACTORS:
        return {},d
    ids=tuple(A)
    vbuy=[v[0] for v in A.values() if v[0]>0]
    vsell=[v[1] for v in A.values() if v[1]>0]
    if not vbuy:
        return {},d
    bought=sum(vbuy); sold=sum(vsell); amount=bought+sold
    # When no sell print exists, evidence about *seller* dispersion is unavailable.
    nets={k:v[0]-v[1] for k,v in A.items()}
    tots={k:v[0]+v[1] for k,v in A.items()}
    n_B=sum(v>0 for v in nets.values()); n_S=sum(v<0 for v in nets.values())
    cap=float(np.median(list(tots.values())))
    most_buy=max(ids,key=lambda k:A[k][0])
    largest=sorted(ids,key=lambda k:(tots[k],A[k][0],A[k][1]),reverse=True)[:2]
    tied_largest_buy = sum(v[0]==A[most_buy][0] for v in A.values())>1
    # For tied maximum overall cash, exclusion of kth actor is ambiguous; use all tied
    # at or above the top-two rank instead of breaking based on actor string or event tie.
    top_any={k for k in ids if tots[k]>=tots[largest[0]]}
    top_two={k for k in ids if tots[k]>=tots[largest[-1]]}
    n_pos=sum(v for v in nets.values() if v>0)
    n_neg=-sum(v for v in nets.values() if v<0)
    n_bi=sum(v[0]>0 and v[1]>0 for v in A.values())
    eb={k for k,v in early.items() if v[0]>0}
    lb={k for k,v in late.items() if v[0]>0}
    es={k for k,v in early.items() if v[1]>0}
    old=eb&lb
    fresh={k for k in lb if k not in early}
    bi_earlier=eb&es
    e_cash=[v[0] for v in early.values() if v[0]>0]
    l_cash=[v[0] for v in late.values() if v[0]>0]
    buy_sorted=sorted(buys_by_time)
    sell_sorted=sorted(sell_by_time)
    tmax=max(buy_sorted) if buy_sorted else None
    tmin=min(buy_sorted) if buy_sorted else None
    prev={k:history.get(k,0) for k in ids}
    yes={k for k,c in prev.items() if c}
    no=set(ids)-yes
    prevb=[A[k][0] for k in yes if A[k][0]>0]
    pos_old=sum(nets[k] for k in yes)
    pos_new=sum(nets[k] for k in no)
    gb=sum(tots[k] for k in yes)
    gn=sum(tots[k] for k in no)
    broad_old=div(sum(A[k][0] for k in yes),bought)
    broad_sell_old=div(sum(A[k][1] for k in yes),sold) if sold else math.nan
    one_side=[k for k,v in A.items() if (v[0]>0)!=(v[1]>0)]
    one_print=[k for k,v in A.items() if v[2]==1]
    small=[k for k,v in A.items() if tots[k]<=cap]
    last_b=buys_by_time[tmax]
    oldest_sell=sell_by_time[sell_sorted[0]] if sell_sorted else {}
    sell_con_burst=max((sum(v.values()) for v in sell_by_time.values()),default=0.)
    most_new_per_sec=Counter(first_time[k] for k in lb if first_time[k]>=t-7)
    buyer_ramp=len(lb)-len(eb)
    recent_gross=sum(last_b.values())+(sum(sell_by_time[tmax].values()) if tmax in sell_by_time else 0.)
    l_b_cash=sum(l_cash)
    if len(vbuy)>2:
        tr_sorted=sorted(vbuy)
        buy_median_without_largest=float(np.median(tr_sorted[:-1]))
    else:
        buy_median_without_largest=math.nan
    lower_buy=float(np.median(vbuy))
    actor_notional_skew=max(vbuy)/max(1e-12,lower_buy)
    first_sec=min(row[0] for row in data)
    last_sec=max(row[0] for row in data)
    price_open=np.median([row[5] for row in data if row[0]==first_sec])
    price_close=np.median([row[5] for row in data if row[0]==last_sec])
    return {
     'buy_hhi_inverse':1-hhi(vbuy),'sell_hhi_inverse':1-hhi(vsell),'all_hhi_inverse':1-hhi(list(tots.values())),
     'count_share_diffuse':1-hhi([v[2]+v[3] for v in A.values()]),
     'cash_count_divergence':div(len(vbuy),len(A))*dominant(vbuy),
     'buyer_sell_entropy_spread':ent(vbuy)-ent(vsell),'buy_top_share_guard':-dominant(vbuy),
     'sell_top_volume_guard':-dominant([-v for v in nets.values() if v<0]) if n_S else math.nan,
     'weighted_whale_skew_reversal':div(sum(A[k][0] for k in small),bought)*div(sell_con_burst,sold) if sold else math.nan,
     'median_buy_ticket_guard':buy_median_without_largest,
     'breadth_signed':div(n_B-n_S,len(A)),'median_actor_flow':float(np.median([div(nets[k],tots[k]) for k in ids])),
     'equal_actor_signed':div(sum(div(nets[k],tots[k]) for k in ids),len(A)),
     'flow_without_largest_buyer':div(sum(nets[k] for k in ids if k!=most_buy),sum(tots[k] for k in ids if k!=most_buy)) if not tied_largest_buy else math.nan,
     'flow_without_two_biggest_traders':div(sum(nets[k] for k in ids if k not in top_two),sum(tots[k] for k in ids if k not in top_two)) if len(top_two)<len(ids) else math.nan,
     'flow_no_bilateral_actors':div(sum(nets[k] for k in one_side),sum(tots[k] for k in one_side)) if one_side else math.nan,
     'buy_outside_whale':div(sum(nets[k] for k in ids if k not in top_any),sum(tots[k] for k in ids if k not in top_any)) if len(top_any)<len(ids) else math.nan,
     'net_signed_concentration':div(n_pos-n_neg,amount)*(1-hhi([v for v in nets.values() if v>0])),
     'independent_small_flow':div(sum(nets[k] for k in small),sum(tots[k] for k in small)),
     'pressure_liquidity_cohort':div(n_B-n_S,amount)*div(n_pos,max(r[4] for r in data)),
     'new_buy_last_window':div(len(fresh),len(lb)) if lb else math.nan,
     'retained_buy_growth':div(sum(late[k][0]-early[k][0] for k in old),amount) if old else math.nan,
     'buy_shares_early_late_drift':hhi(e_cash)-hhi(l_cash),
     'churn_low_positive_build':div(len(old),len(eb|lb))*div(n_pos-n_neg,amount)*(1-div(n_bi,len(A))),
     'switch_seller_to_buyer':div(len((es-eb)&lb),len(es-eb)) if es-eb else math.nan,
     'switch_away_from_churn':div(sum(late[k][0]-late[k][1] for k in bi_earlier),amount) if bi_earlier else math.nan,
     'buy_final_concentration_break':dominant(e_cash)-dominant(l_cash) if e_cash and l_cash else math.nan,
     'single_actor_fade':dominant(e_cash)*div(sum(late[k][0] for k in fresh),l_b_cash) if e_cash and l_cash else math.nan,
     'repeat_small_print_guard':div(sum(nets[k] for k in ids if A[k][2]<2 or tots[k]>cap),amount),
     'recent_sell_reabsorb':div(sum(early[k][1] for k in es-eb),sold)*div(len(fresh),len(lb)) if sold and lb else math.nan,
     'repeat_buy_distributed':broad_old*(1-hhi(prevb)),
     'unused_buy_dominance':div(pos_new,gn) if no else math.nan,
     'repeat_vs_first_net':div(pos_old,gb)-div(pos_new,gn) if yes and no else math.nan,
     'first_vs_repeat_net':div(pos_new,gn)-div(pos_old,gb) if yes and no else math.nan,
     'prior_cross_mint_activity_fade':-math.log1p(div(sum(prev.values()),len(A))),
     'prior_cross_mint_activity_confirm':math.log1p(div(sum(prev.values()),len(A)))*div(n_pos-n_neg,amount),
     'diverse_prior_actor_cohort':1-hhi([prev[k] for k in ids if A[k][0]>0 and prev[k]>0]),
     'positive_old_other_ratio':broad_old-broad_sell_old,
     'recurrence_unconcentrated':-dominant(prevb) if prevb else math.nan,
     'new_old_agreement':min(div(pos_old,gb),div(pos_new,gn)) if yes and no else math.nan,
     'buy_spacing_capacity':div(tmax-tmin,len(vbuy)) if tmin is not None else math.nan,
     'few_outsize_clock_spikes':-div(max((sum(v.values()) for v in buys_by_time.values()),default=0.),bought),
     'serial_new_visit':div(len(most_new_per_sec),max(1,len(buy_sorted))),
     'sell_clock_impulse_fade':div(sell_con_burst,sold)*div(len(fresh),len(lb)) if sold and lb else math.nan,
     'distributed_last_buy_timing':(1-hhi(l_cash))*(1-hhi([sum(buys_by_time[s].values()) for s in buy_sorted if s>=t-7])),
     'clock_actor_alignment':div(buyer_ramp,len(A))*(1-div(sell_con_burst,sold)) if sold else math.nan,
     'buy_repeat_outside_dense_second':div(sum(len(ss)-1 for ss in buyer_times.values()),sum(v[2] for v in A.values())),
     'flow_fresh_dual_guard':div(sum(last_b.values())-(recent_gross-sum(last_b.values())),recent_gross)*(1-hhi(list(last_b.values()))),
     'asymmetric_buy_restraint':div(sell_con_burst,sold)*(1-hhi(vbuy)) if sold else math.nan,
     'timed_first_sell_reversal':div(len(oldest_sell),len(vsell))*div(len(lb),len(vbuy)) if oldest_sell else math.nan,
     'participation_balance':div(len(vbuy)-len(vsell)-n_bi,len(A)),
     'gross_net_gap_small':div(n_pos+n_neg,amount),
     'buy_net_retention':div(n_pos,bought),
     'seller_net_retention_fade':1-div(n_neg,sold) if sold else math.nan,
     'beneficial_buy_skew':-actor_notional_skew,
     'least_repeated_first_mask':div(sum(nets[k] for k in one_print),amount) if one_print else math.nan,
     'volume_direction_entropy':div(n_pos-n_neg,amount)*(1-ent([n_pos,n_neg])),
     'buy_sell_imbalance_capped':div(sum(max(-cap,min(cap,v)) for v in nets.values()),amount),
     'price_agent_support_ratio':max(0.,div(n_B-n_S,len(A)))*max(0.,math.log(price_close/price_open)) if first_sec!=last_sec else 0.,
     'rate_with_coverage':div(len(A),max(1,last_second-first_second+1))*coverage,
    },d

def derived_rows(tapes, rows):
    # Distinct ephemeral integers scoped only to this archive member.
    actor_idx={}
    def actor(k):
        if not k:
            return 0
        return actor_idx.setdefault(k,len(actor_idx)+1)
    def stream(mint,tape):
        return ((r[0],mint,actor(r[1])) for r in tape if r[1])
    chronological=merge(*(stream(mint,tape) for mint,tape in tapes.items()),key=lambda x:x[0])
    cursor=next(chronological,None)
    histories=defaultdict(dict)
    out=[]
    for r in sorted(rows,key=lambda x:(x.decision_time,x.id)):
        t=r.decision_time
        start=t-LOOKBACK+1
        while cursor is not None and cursor[0]<start:
            ts,other,key=cursor
            histories[key][other]=ts
            cursor=next(chronological,None)
        tape=matched_window(tapes.get(r.mint,()),t)
        tape=[(s,actor(k),*rest) for s,k,*rest in tape]
        members={item[1] for item in tape if item[1]}
        earlier={k:sum(m!=r.mint and start-WINDOW_S<=s<start for m,s in histories.get(k,{}).items()) for k in members}
        f,_=features(tape,t,earlier,start)
        strict_depth=next((float(np.expm1(s[5])) for s in reversed(r.steps) if s[6]>.5),None)
        out.append((replace(r,depth_sol=strict_depth),f))
    return out

def evaluate(corpus,m_path,archive,p_path,out,ledger):
    m=json.loads(m_path.read_bytes())
    if m.get('fresh_holdout') is not False or m.get('tier')!='archive_proxy' or m['execution']['size_usd']!=LOT_USD:
        raise ValueError('requires reused archive and fixed lot')
    if sha(archive)!=PIN or m['source_sha256']!=PIN:
        raise ValueError('raw archive SHA mismatch')
    rows,rejects,digest=load_records(corpus)
    if digest!=m['corpus_sha256'] or len({r.venue for r in rows})!=1:
        raise ValueError('manifest or venue mismatch')
    split=m['split_meta']
    tr,va,te,cv,ct=chronological_split(rows,split['validation']['from_s'],split['test']['from_s'])
    if [len(tr),len(va),len(te)]!=[8160,6310,3335] or len({r.day for r in te})!=1 or any(datetime.fromtimestamp(r.decision_time,timezone.utc).month!=10 for r in te):
        raise ValueError('requires actor data for exactly the pinned core cohort')
    if any(len(part)!=len([r for r in part if r.source==COHORTS[k]]) for k,part in [('train',tr),('validation',va),('test',te)]):
        raise ValueError('unsupported cohort identity')
    psha=save_frozen(p_path,protocol(digest,cv,ct))
    va=[r for r in va if confirmed_before(r,ct)]
    raw_counts={}
    d=[]
    with ZipFile(archive) as tape_zip:
        for k,r in zip(('train','validation','test'),(tr,va,te),strict=True):
            _,tape,counts=read_member(tape_zip,COHORTS[k])
            raw_counts[k]=dict(counts)
            d.append(derived_rows(tape,r))
            del tape
    rr=[[obs[0] for obs in g] for g in d]
    results=[]
    skipped=[]
    total=Counter()
    for name,family,description in RULE_LIST:
        a,b,c=(np.array([f.get(name,math.nan) for _,f in group]) for group in d)
        ta,tv,tt=(np.isfinite(x) for x in (a,b,c))
        if ta.sum()<MIN_TRAIN:
            skipped.append({'mechanism_id':name,'finite_training_support':int(ta.sum()),'reason':'no support'})
            continue
        threshold=float(np.nanquantile(a[ta],Q))
        valid=screen(rr[1],(b>threshold)&tv,tv,SEED,N_PATHS)
        test=screen(rr[2],(c>threshold)&tt,tt,SEED,N_PATHS)
        rec=dict(author='rules',experiment_id='marathon-rules-G-'+name,mechanism_id='G-'+name,
                 family=family,description=description,kind='hypothesis',status='scored',
                 timestamp=datetime.now(timezone.utc).isoformat(),
                 train_n=int(sum(ta)),source_sha=digest,priced_n=test['base']['counts']['priced_exits'],
                 matched_strict=test['matched_strict'],prediction_sha=test['selected_mask_sha256'],
                 score_sha=sha256(canon([name,threshold])).hexdigest(),
                 outcome_sha=sha256(canon(test)).hexdigest(),
                 validation_pass=passes(valid),test_descriptive_pass=passes(test),
                 validation=valid,test=test)
        total.update(scored=1,validation_pass=int(passes(valid)),test_pass=int(passes(test)),
                     both_pass=int(passes(valid) and passes(test)),
                     positive_late_cash=int(test['base']['free_usd']>20.),
                     late_with_signal=int(test['selected']>0),late_with_priced=int(rec['priced_n']>0),
                     late_strictly_matched=int(rec['matched_strict']))
        results.append(rec)
        if ledger:
            with ledger.open('a') as f:
                f.write(canon(rec).decode()+'\n')
    doc=dict(frozen_sha256=psha,source_sha256=digest,counts=dict(total),skipped=skipped,
             distinct_test_masks=len({r['prediction_sha'] for r in results}),rejected_data=rejects,
             raw_counts=raw_counts,train_size=len(rr[0]),validation_size=len(rr[1]),test_size=len(rr[2]),
             results=results,enable_live=False)
    out.write_bytes(canon(doc)+b'\n')
    print(json.dumps({k:v for k,v in doc.items() if k!='results'},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--corpus',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--ledger',type=Path)
    a=p.parse_args()
    evaluate(a.corpus,a.manifest,a.archive,a.frozen,a.out,a.ledger)

if __name__=='__main__':
    main()
