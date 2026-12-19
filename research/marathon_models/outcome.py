"""Alternative payoff-factorizations and survival within a fixed archive scenario."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression, Ridge

from .models import binned_states, standardize, summarized

EVENT_MODELS = {
    "hurdle_logit","competing_multinomial","split_tail_severity","pooled_logit_hazard",
    "product_limit_hazard","aalen_hazard","cox_breslow"
}


def probability(x,y,xe,cls=1):
    if len(y)<30:
        raise ValueError("insufficient event training support")
    if len(set(y))==1:
        return np.full(len(xe),float(y[0]==cls))
    m=LogisticRegression(C=.7,max_iter=150).fit(x,y)
    return m.predict_proba(xe)[:,np.where(m.classes_==cls)[0][0]] if cls in m.classes_ else np.zeros(len(xe))


def regression(x,y,xe, alpha=45):
    if len(y)<30:
        raise ValueError("insufficient conditional magnitude support")
    return Ridge(alpha=alpha).fit(x,y).predict(xe)


def person_period(rows,grid):
    """Exactly entered, mature rows: unknown is right-censored at archive bound."""
    if any(r.status not in {"closed","unknown"} or r.entry_time is None for r in rows):
        raise ValueError("archive survival conditions on an observed entry")
    has_output=np.array([r.status=="closed" for r in rows])
    timed=np.array([r.exit_time-r.entry_time if r.status=="closed" else grid[-1] for r in rows])
    if not np.all(np.isin(timed,grid)):
        raise ValueError(f"exit delays outside frozen grid: {sorted(set(timed)-set(grid))}")
    if any((r.label_ready_time is None or r.label_ready_time<r.entry_time+grid[-1])
           for r in rows if r.status=="unknown"):
        raise ValueError("unknown label matures before full fixed deadline")
    return timed,has_output


def survival_product(p):
    z=np.asarray(p,dtype=float)
    if z.ndim!=2 or not np.isfinite(z).all() or np.any((z<0.)|(z>1.)):
        raise ValueError("invalid conditional hazard")
    return 1-np.prod(1-z,axis=1)


def hazards(name,x,xe,s,se,time,event,grid):
    evals=[]
    if name=="pooled_logit_hazard":
        blocks=[]; ya=[]
        for i,k in enumerate(grid):
            risk=time>=k
            h=np.tile(np.eye(len(grid))[i],(risk.sum(),1))
            blocks.append(np.c_[x[risk],h]); ya.extend((event[risk] & (time[risk]==k)).astype(int))
        xx=np.concatenate(blocks); yy=np.asarray(ya,dtype=int)
        m=LogisticRegression(C=.55,max_iter=120).fit(xx,yy)
        for i,k in enumerate(grid):
            ee=np.tile(np.eye(len(grid))[i],(len(xe),1))
            evals.append(m.predict_proba(np.c_[xe,ee])[:,1])
    elif name=="product_limit_hazard":
        for k in grid:
            risk=time>=k
            full_n=risk.sum(); d=event & (time==k)
            if not full_n: raise ValueError("missing risk-set support")
            default=float(d.sum()/full_n)
            tab={}
            for grp,o in zip(s[risk],d[risk],strict=True):
                key=tuple(grp)
                n,yes=tab.get(key,(0,0))
                tab[key]=(n+1,yes+int(o))
            z=[]
            for g in se:
                n,yes=tab.get(tuple(g),(0,0))
                z.append((yes+28*default)/(n+28))
            evals.append(z)
    elif name=="aalen_hazard":
        for k in grid:
            risk=time>=k
            event_k=(event[risk]&(time[risk]==k)).astype(float)
            evals.append(np.clip(regression(x[risk],event_k,xe,alpha=160),0,1))
    elif name=="cox_breslow":
        by_time=[(x[time>=k],x[event & (time==k)]) for k in grid]
        n=max(1,int(event.sum()))
        def loss(b):
            value=.035*float(b@b); grad=.07*b
            for risk, hit in by_time:
                if not len(hit): continue
                z=risk@b
                den=logsumexp(z)
                w=np.exp(z-den)
                value+=(len(hit)*den-float((hit@b).sum()))/n
                grad+=(len(hit)*(risk.T@w)-hit.sum(0))/n
            return value,grad
        res=minimize(loss,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,options={"maxiter":100})
        if not res.success: raise ValueError(f"Cox solver: {res.message}")
        b=res.x
        surge=np.exp(np.clip(xe@b,-30,30))
        for risk,hit in by_time:
            increment=np.exp(np.log(len(hit))-logsumexp(risk@b)) if len(hit) else 0.
            evals.append(-np.expm1(-increment*surge))
    else:
        raise ValueError(name)
    return survival_product(np.asarray(evals).T)


def fit_predict(name, tr, y, te, rows, prereg):
    trsum, tesum=standardize(summarized(tr),summarized(te))
    priced=np.isfinite(y[:,0])
    entered=np.isfinite(y[:,1])
    ready=np.isfinite(y[:,2])
    if np.any((priced|entered)&~ready):
        raise ValueError("inconsistent timing masks")
    e=(entered & ready)
    n=(~entered & ready)
    u=entered & ~priced
    # This application has archived extra unknown-entry and failed-submit costs.
    # Average within outcome cohorts estimated only in matured July, never from test.
    miss_fee=float(np.mean([-y[i,2] for i in np.flatnonzero(n)]))
    locked=float(np.mean([-y[i,2] for i in np.flatnonzero(u)]))
    if not np.isfinite(miss_fee+locked):
        raise ValueError("missing event state support")
    yp=regression(trsum[priced],y[priced,0],tesum)
    p_enter=probability(trsum[ready],entered[ready].astype(int),tesum)
    if name=="hurdle_logit":
        p_exit=probability(trsum[e],priced[e].astype(int),tesum)
    elif name in {"competing_multinomial","split_tail_severity"}:
        states=np.where(~entered,0,np.where(~priced,1,2))
        if name=="split_tail_severity":
            states=np.where(priced & (y[:,0]>0),3,states)
        fit=LogisticRegression(C=.7,max_iter=150).fit(trsum[ready],states[ready])
        expected=np.arange(4 if name=="split_tail_severity" else 3)
        if not np.array_equal(fit.classes_,expected):
            raise ValueError("not all event classes have training support")
        pr=fit.predict_proba(tesum)
        if name=="split_tail_severity":
            neg=(states==2)&priced
            pos=(states==3)&priced
            rneg=np.minimum(0,regression(trsum[neg],y[neg,0],tesum))
            rpos=np.maximum(0,regression(trsum[pos],y[pos,0],tesum))
            floor=np.maximum(pr[:,2]+pr[:,3],1e-8)
            yp=(pr[:,2]*rneg+pr[:,3]*rpos)/floor
            p_entry=1-pr[:,0]
            p_exit=(pr[:,2]+pr[:,3])/np.maximum(p_entry,1e-8)
            p_enter=p_entry
        else:
            p_enter=1-pr[:,0]
            p_exit=pr[:,2]/np.maximum(p_enter,1e-8)
    else:
        grid=prereg["survival_grid"]
        timed, event=person_period([rows[i] for i in np.flatnonzero(e)],grid)
        p_exit=hazards(name,trsum[e],tesum,binned_states(tr[e]),binned_states(te),timed,event,grid)
    cost=prereg["additional_adverse_cost_fraction"]; stake=prereg["stake_usd"]
    joint=p_enter*(p_exit*stake*(yp-cost) -(1-p_exit)*locked) -(1-p_enter)*miss_fee
    return np.c_[yp,p_exit,joint], []
