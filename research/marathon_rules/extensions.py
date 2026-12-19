"""Predeclared complementary banks: moderator-state and independent causal shape contrasts."""
from dataclasses import replace
import math

import numpy as np

from .run import BANK, primitive_features

# C uses one frozen action per signal+moderator. Matching occurs inside the moderator state.
# Sparse/deep are proxy features, and a moderator itself is not a causal economic claim.
SIGNALS = (
    ('ret_recent','r_last','last-price momentum'),
    ('ret_fade','fade','last-shock reversal'),
    ('ret_cross','efficiency','path-efficient directional move'),
    ('flow_tail','flow_tail','late signed flow'),
    ('flow_acc','flow_accel','signed flow acceleration'),
    ('capacity_pressure','depth_flow','cash flow per virtual reserve'),
    ('breadth_total','breadth','buyer-seconds breadth'),
    ('activity_expand','volume_growth','recent participation acceleration'),
    ('reclaim_low','low_reclaim','return from observed trough'),
)
CONTEXTS = (
    ('deep','depth','above','deep virtual reserve'),
    ('shallow','depth','below','shallow virtual reserve'),
    ('dense','occupied','above','active recent tape'),
    ('thin','occupied','below','intermittent tape'),
    ('volatile','stability','below','large recent realized path variance'),
    ('calm','stability','above','contained recent realized path variance'),
    ('fresh','fresh','above','freshest previous exchange'),
    ('diffuse','diffusion','above','low SOL per buyer-second'),
)

# One-sided assertions from genuinely different path statistics, no lookback grid.
# A slice of 5 seconds means 5 calendar/event seconds, not 5 arbitrary blobs.
SHAPES = (
    ('up_streak','serial direction','trailing consecutive nonflat positive moves'),
    ('down_streak_reversal','serial direction','trailing consecutive nonflat negative moves reverse'),
    ('zigzag_reversion','serial direction','frequent opposite directions predict reversal of latest move'),
    ('lag_one_alignment','serial direction','positive signed serial return covariance with recent rise'),
    ('up_majority','serial direction','ratio of positive transitions, ignoring magnitude'),
    ('rebound_early','path location','trough arrived early and remaining path recovered'),
    ('recovery_late','path location','trough arrived late and a sharp partial recovery follows'),
    ('wide_near_high','path location','large range and near upper endpoint indicate possible breakout'),
    ('wide_near_low_reversal','path location','large range and near lower endpoint indicate possible reversion'),
    ('breakout_first','path location','latest move first exceeds all previous close levels'),
    ('breakout_second','path location','latest reiterates a prior upward breakout'),
    ('breakdown_failure','path location','interior low is followed by recovery of starting level'),
    ('return_age_decay','serial direction','recency-discounted signed movement'),
    ('directional_noise','serial direction','positive skew of prior realized move distribution'),
    ('flow_align','flow and price linkage','same-sign cash pressure and move over occupied seconds'),
    ('flow_leads','flow and price linkage','earlier cash pressure agreeing with next trade-price change'),
    ('flow_against_move','flow and price linkage','recent positive cash flow during price weakness'),
    ('sell_then_buy','flow and price linkage','prior net sells then more recent net buys with recent gain'),
    ('flow_per_trade','flow and price linkage','last signed SOL per logged trade'),
    ('volume_price_eff','flow and price linkage','rising cash participation per unit of realized price movement'),
    ('attemptable_cash','capacity split','recent share of sell volume is low while reserve is rising'),
    ('depth_adjusted_up','capacity split','upward movement observed relative to latest reserve draw'),
    ('reserve_flow_skew','capacity split','signed buying in shallow earlier seconds exceeds later deep seconds'),
    ('reserve_stable_flow','capacity split','signed demand holds while relative reserve fluctuation is small'),
    ('reserve_trend_persist','capacity split','reserve time slope sustained over both early and late windows'),
    ('high_depth_rebound','capacity split','reserve rebounded from local low and current depth is above prior median'),
    ('low_impact_then_flow','capacity split','low-impact occupied second followed by positive normalized aggregate flow'),
    ('clock_shock_with_flow','capacity split','fresh jump and same-direction recent SOL pressure in an occupied second'),
    ('size_concentration_low','participation shape','low concentration of cash volume across occupied seconds'),
    ('buyer_concentration_low','participation shape','low concentration of buyer-seconds across occupied seconds'),
    ('volume_last_max','participation shape','late wave of relatively high volume with signed cash demand'),
    ('buyer_diffusion_late','participation shape','recent buyer-seconds per SOL improves over initial window'),
    ('buyer_arrival_ramp','participation shape','later positive buyer-seconds slope exceeds earlier slope'),
    ('buyer_price_disagree','participation shape','demand breadth slope rising without price acceleration'),
    ('volume_cluster_after_pause','fine clock proxy','a recent isolated gap followed by clustered SOL activity'),
    ('late_clock_ramp','fine clock proxy','occupied seconds become closer together late'),
    ('flow_occupation_mix','fine clock proxy','positive demand persists per total seconds, including silence'),
    ('price_action_regular','fine clock proxy','positive changes occur without irregular trade spacing'),
    ('max_step_time_decay','fine clock proxy','largest positive move remains recently observed'),
    ('fresh_deep_sells_rejected','fine clock proxy','fresh visible recovery after deep sell-pressure occupancy'),
)

def protocol_ext(base, bank):
    out={**base,'bank':bank,'control_quantile':.90,'moderator_quantile':.50,
         'state_definition':CONTEXTS if bank=='C' else (),
         'signal_definition':SIGNALS if bank=='C' else SHAPES,
         'fit':'all strictly earlier training feature rows; no outcomes for thresholds',
         'active_rule':'C restrict to moderator half estimated on July and use 90th pct among conditional July training; D 90th percentile among finite July; strict greater',
         'strata':base['strata']+'; C same predefined state',
         'registered_after':'after launch of initial A/B exploration; no use of A/B winner identity to propose C/D',
         }
    return out

def features_ext(partitions,bank):
    order=[x[3] for x in BANK] if bank=='C' else [x[0] for x in SHAPES]
    chunks=[]
    for rr in partitions:
        local=[]; m=[]
        for r in rr:
            if bank=='C':
                fs,d=primitive_features(r)
            else:
                fs,d=shape_features(r)
            m.append([fs.get(k,math.nan) for k in order])
            local.append(replace(r,depth_sol=d))
        chunks.append((local,np.asarray(m,dtype=float)))
    return {f:i for i,f in enumerate(order)},chunks

def shape_features(r):
    prim, depth=primitive_features(r)
    if not prim:
        return {},depth
    s=np.asarray(r.steps,dtype=float)
    times=np.asarray(r.step_times)
    take=s[:,6]>.5
    x=s[take]
    t=times[take]
    if len(t)<3:
        return {},depth
    p=x[:,4]
    diff=np.diff(p)
    g=np.diff(t)
    speed=diff/g
    v=np.expm1(x[:,1]); n=np.expm1(x[:,0]); b=np.expm1(x[:,3]); d=np.expm1(x[:,5])
    signed=v*(2*x[:,2]-1)
    signs=np.sign(diff)
    streak=next((k for k,s in enumerate(reversed(signs)) if s!=signs[-1]), len(signs))
    amp=float(max(p)-min(p))
    agemax=int(t[-1]-t[1+int(np.argmax(speed))])
    i_low=int(np.argmin(p))
    side_tail=prim['flow_tail']
    k=len(p)//2
    lowhalf=(i_low<k)
    tail_ratio=lambda a: float(sum(a[k:])/(max(1,int(t[-1]-t[k]+1))))
    early_ratio=lambda a: float(sum(a[:k])/(max(1,int(t[k]-t[0]))))
    trend=lambda a: float((a[-1]-a[0])/max(1,int(t[-1]-t[0])))
    hhi=lambda a: float(a@a/max(1e-12,sum(a)**2))
    peak1=float(max(p[:-1])); peak2=float(max(p[:-2]))
    pos=p[-1]-min(p)
    g1=float(np.mean(g[:max(1,len(g)//2)])); g2=float(np.mean(g[len(g)//2:]))
    vlate=tail_ratio(v); vearly=early_ratio(v)
    depth_var=float(np.std(d))/max(1e-12,float(np.mean(d)))
    late=(int(t[-1]-t[-2])==1)
    return dict(
        up_streak=streak*max(0.,signs[-1]),down_streak_reversal=streak*max(0.,-signs[-1]),
        zigzag_reversion=-float(np.mean(signs[:-1]*signs[1:]))*(-min(0.,float(diff[-1]))),
        lag_one_alignment=float(speed[:-1]@speed[1:])/max(1,len(speed)-1)*float(np.sign(diff[-1])),
        up_majority=float(np.mean(diff>0)),
        rebound_early=pos*(int(t[-1]-t[i_low])/max(1,int(t[-1]-t[0]))) if lowhalf else 0.,
        recovery_late=pos/max(1,int(t[-1]-t[i_low])) if not lowhalf else 0.,
        wide_near_high=pos*pos/max(1e-12,amp)*amp,wide_near_low_reversal=(amp-pos)**2,
        breakout_first=max(0.,float(p[-1]-peak1)) if p[-2]<=peak2 else 0.,
        breakout_second=max(0.,float(min(p[-1],p[-2])-peak2)),
        breakdown_failure=pos if 0<i_low<len(p)-1 and p[-1]>=p[0] else 0.,
        return_age_decay=float(np.exp(-(t[-1]-t[1:])/3.) @ diff),
        directional_noise=float(np.mean((speed-np.mean(speed))**3)),
        flow_align=float(signed[1:]@speed)/max(1e-12,sum(v)),
        flow_leads=float(signed[:-1]@speed)/max(1e-12,sum(v)),
        flow_against_move=max(0.,side_tail)*max(0.,-float(sum(diff))),
        sell_then_buy=max(0.,-early_ratio(signed))*max(0.,tail_ratio(signed))*max(0.,diff[-1]),
        flow_per_trade=float(signed[-1]/max(1,n[-1])),
        volume_price_eff=math.log1p(vlate/max(.001,float(np.sum(abs(speed)))))*int(p[-1]>=p[0]),
        attemptable_cash=side_tail*max(0.,float(d[-1]-d[k])),
        depth_adjusted_up=float(prim['r_full']/max(1e-12,d[-1])),
        reserve_flow_skew=float(np.mean(signed[d<=np.median(d)]/np.maximum(d[d<=np.median(d)],1e-12)))
            -float(np.sum(signed[d>np.median(d)]/np.maximum(d[d>np.median(d)],1e-12)))/max(1,int(np.sum(d>np.median(d)))),
        reserve_stable_flow=prim['flow']*math.exp(-10*depth_var),
        reserve_trend_persist=min(float(d[-1]-d[k])/max(1,int(t[-1]-t[k])),float(d[k]-d[0])/max(1,int(t[k]-t[0]))),
        high_depth_rebound=float(d[-1]-np.min(d)) if d[-1]>np.median(d) else 0.,
        low_impact_then_flow=prim['depth_flow']*math.exp(-30*abs(float(diff[-2]))),
        clock_shock_with_flow=diff[-1]*max(0.,side_tail) if late else 0.,
        size_concentration_low=-hhi(v),buyer_concentration_low=-hhi(b),
        volume_last_max=max(0.,tail_ratio(v)-early_ratio(v))*max(0.,side_tail),
        buyer_diffusion_late=tail_ratio(b)/max(.001,vlate)-early_ratio(b)/max(.001,vearly),
        buyer_arrival_ramp=float((b[-1]-b[k])/max(1,int(t[-1]-t[k]))-(b[k]-b[0])/max(1,int(t[k]-t[0]))),
        buyer_price_disagree=max(0.,trend(b))*max(0.,-float(prim['accel'])),
        volume_cluster_after_pause=tail_ratio(v)*max(0.,g1-g2),
        late_clock_ramp=g1-g2,flow_occupation_mix=float(sum(signed))/max(1,int(t[-1]-t[0])),
        price_action_regular=prim['r_full']/max(1.,float(np.std(g))),
        max_step_time_decay=max(0.,float(max(speed)))*math.exp(-agemax/3),
        fresh_deep_sells_rejected=max(0.,-early_ratio(signed))*pos/max(1,int(r.decision_time-t[-1])),
    ),depth

def predictions_ext(chunks,idx,bank):
    if bank=='C':
        for s,f,idea in SIGNALS:
            a=idx[f]
            for state,g,direction,description in CONTEXTS:
                if f==g:
                    continue
                b=idx[g]
                split=float(np.nanquantile(chunks[0][:,b],.5))
                state_m=[(z[:,b]>=split if direction=='above' else z[:,b]<split)&np.isfinite(z[:,a])&np.isfinite(z[:,b])
                         for z in chunks]
                if not any(state_m[0]):
                    continue
                threshold=float(np.nanquantile(chunks[0][state_m[0],a],.9))
                yield s+'__'+state,'moderator '+description,idea+' within '+description,.9,threshold,[
                    (z[:,a]>threshold)&keep for z,keep in zip(chunks[1:],state_m[1:],strict=True)],state_m[1:]
    else:
        for name,family,description in SHAPES:
            c=idx[name]
            finite=[np.isfinite(z[:,c]) for z in chunks]
            threshold=float(np.nanquantile(chunks[0][finite[0],c],.9))
            yield name,family,description,.9,threshold,[(z[:,c]>threshold) for z in chunks[1:]],finite[1:]
