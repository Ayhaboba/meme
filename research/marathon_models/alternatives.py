"""Second-bank mathematical heads. Unlabeled evaluation rows do not train anything."""
from __future__ import annotations

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import MiniBatchDictionaryLearning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import SplineTransformer

from .models import bins, standardize, summarized


def student_expectile(name,x,y,xe):
    fit=Ridge(alpha=35).fit(x,y)
    for _ in range(12):
        resid=y-fit.predict(x)
        if name=="student_t_location":
            s=max(1e-5,1.4826*np.median(np.abs(resid-np.median(resid))))
            w=5/(4+np.square(resid/s))
        else:
            w=np.where(resid<0,.65,.35)
        fit.fit(x,y,sample_weight=w)
    return fit.predict(xe)


def duan(x,y,xe,ts,embargo):
    def forward(y): return np.sign(y)*np.log1p(np.abs(y)/.1)
    def inverse(u): return np.sign(u)*.1*np.expm1(np.abs(u))
    z=forward(y)
    split=int(ts[max(1,len(x)*4//5)])
    fit=ts+embargo<split
    check=ts>=split
    if fit.sum()<120: raise ValueError("insufficient earlier residual-fit rows")
    preliminary=Ridge(alpha=45).fit(x[fit],z[fit])
    # Calibration residuals from disjoint later July, never evaluation rows.
    err=z[check]-preliminary.predict(x[check])
    if len(err)<30: raise ValueError("insufficient residual calibration")
    rank=np.quantile(err,np.linspace(.0078125,.9921875,64))
    fit=Ridge(alpha=45).fit(x,z)
    return inverse(np.clip(fit.predict(xe)[:,None]+rank[None,:],-8,8)).mean(1)


def ordinal(x,y,xe):
    thresholds=np.unique(np.quantile(y,[.12,.28,.50,.72,.88]))
    cdf=[]
    for z in thresholds:
        event=(y<=z).astype(int)
        if len(set(event))<2: continue
        cdf.append(LogisticRegression(C=.55,max_iter=120).fit(x,event).predict_proba(xe)[:,1])
    if not cdf: return np.full(len(xe),y.mean())
    t=[z for z in thresholds if np.min(y)<=z<np.max(y)]
    groups=np.searchsorted(t,y,side="left")
    means=[y[groups==i].mean() if (groups==i).any() else y.mean() for i in range(len(t)+1)]
    c=np.maximum.accumulate(np.array(cdf).T,axis=1)
    probs=np.diff(np.c_[np.zeros(len(xe)),c,np.ones(len(xe))],axis=1)
    return probs@means


def local_linear(x,y,xe):
    nn=NearestNeighbors(n_neighbors=95,n_jobs=1).fit(x)
    d,idx=nn.kneighbors(xe)
    out=[]
    for from_i in range(0,len(xe),128):
        ind=idx[from_i:from_i+128]
        u=x[ind]-xe[from_i:from_i+128,None,:]
        z=np.concatenate((np.ones((*u.shape[:2],1)),u),axis=2)
        rr=d[from_i:from_i+128]
        ww=np.exp(-np.square(rr/np.maximum(rr[:,-1:],1e-5)))
        sx=z*ww[:,:,None]
        gm=z.transpose(0,2,1)@sx
        penalty=np.diag(np.r_[0.,np.full(x.shape[1],15.)])
        rhs=sx.transpose(0,2,1)@y[ind][:,:,None]
        coef=np.linalg.solve(gm+penalty,rhs)
        out.extend(coef[:,0,0])
    return np.array(out)


def pursuit(x,y,xe):
    # Three supervised one-dimensional smoothers in sequence, no test refit.
    center=float(y.mean()); resid=y-center
    out=np.full(len(xe),center)
    xx=x
    for _ in range(3):
        beta=Ridge(alpha=12).fit(xx,resid).coef_
        n=float(np.linalg.norm(beta))
        if n<1e-10: break
        beta/=n
        z=(xx@beta)[:,None]; ze=(xe@beta)[:,None]
        spline=SplineTransformer(n_knots=7,degree=2,include_bias=True).fit(z)
        st=spline.transform(z)
        f=Ridge(alpha=20).fit(st,resid)
        resid-=.65*f.predict(st)
        out+=.65*f.predict(spline.transform(ze))
    return out


def pairwise(x,y,xe,seed,ts,start,embargo):
    # Readiness/purge handled by runner; calibration cutoff is in calendar time.
    cut=int(start+(int(ts[-1])-start)*.75)
    fit=np.flatnonzero(ts+embargo<cut)
    check=np.flatnonzero(ts>=cut)
    if min(len(fit),len(check))<120:
        raise ValueError("too few distinct July rows for disjoint rank calibration")
    rng=np.random.default_rng(seed)
    i,j=rng.choice(fit,size=(2,30000))
    take=y[i]!=y[j]
    if take.sum()<100: raise ValueError("too few pairwise distinct outcomes")
    rank=LogisticRegression(C=.4,fit_intercept=False,max_iter=160)
    rank.fit(x[i[take]]-x[j[take]],(y[i[take]]>y[j[take]]).astype(int))
    c=IsotonicRegression(out_of_bounds="clip").fit(rank.decision_function(x[check]),y[check])
    return c.predict(rank.decision_function(xe))


def signed_states(seq):
    return np.where(seq[:,:,6]==0,0,np.where(seq[:,:,2]<.35,1,np.where(seq[:,:,2]>.65,3,2)))


def hmm_probs(obs, pi, a, b):
    n,t=obs.shape
    alpha=np.empty((n,t,len(pi))); scale=np.empty((n,t)); beta=np.ones_like(alpha)
    u=pi*b[:,obs[:,0]].T
    scale[:,0]=np.maximum(u.sum(1),1e-12); alpha[:,0]=u/scale[:,0,None]
    for k in range(1,t):
        u=(alpha[:,k-1]@a)*b[:,obs[:,k]].T
        scale[:,k]=np.maximum(u.sum(1),1e-12); alpha[:,k]=u/scale[:,k,None]
    for k in range(t-2,-1,-1):
        beta[:,k]=((b[:,obs[:,k+1]].T*beta[:,k+1])@a.T)/scale[:,k+1,None]
    return alpha,beta,scale


def latent_hmm(train,other):
    obs=signed_states(train)
    pi=np.full(3,1/3)
    a=np.full((3,3),.15)+np.diag([.55]*3)
    b=np.array([[.70,.10,.10,.10],[.15,.62,.13,.10],[.15,.10,.13,.62]])
    for _ in range(10):
        aa,bb,s=hmm_probs(obs,pi,a,b)
        gamma=aa*bb
        gamma/=gamma.sum(2,keepdims=True)
        s_a=np.full((3,3),.8)
        for k in range(obs.shape[1]-1):
            u=b[:,obs[:,k+1]].T*bb[:,k+1]/s[:,k+1,None]
            s_a+=a*(aa[:,k].T@u)
        s_b=np.array([gamma[obs==k].sum(0) for k in range(4)]).T+1.
        pi=(gamma[:,0].sum(0)+1)/(len(gamma)+3)
        a=s_a/s_a.sum(1,keepdims=True); b=s_b/s_b.sum(1,keepdims=True)
    def transform(o):
        af,_,_=hmm_probs(o,pi,a,b)
        return np.c_[af[:,-1],af[:,-4:].mean(1),af.mean(1)]
    return transform(obs),transform(signed_states(other))


def reservoir(tr,te,seed):
    rng=np.random.default_rng(seed)
    rec=rng.normal(size=(28,28)); rec*=.82/max(abs(np.linalg.eigvals(rec)))
    drive=rng.normal(size=(7,28))/np.sqrt(7)
    def transform(seq):
        st=np.zeros((len(seq),28))
        avg=np.zeros_like(st)
        for q in range(seq.shape[1]):
            st=np.tanh(.35*np.clip(seq[:,q],-8,8)@drive+st@rec)
            avg+=st/seq.shape[1]
        return np.c_[st,avg]
    return transform(tr),transform(te)


def kalman(seq):
    # Shared random-walk slope and level; predict every second, update only on observations.
    n,L,_=seq.shape
    x=np.zeros((n,2)); P=np.broadcast_to(np.eye(2),(n,2,2)).copy()
    a=np.array([[1.,1.],[0.,.70]])
    R=.025; Q=np.diag([.002,.0008]); shocks=np.zeros(n)
    for t in range(L):
        x=x@a.T
        P=a@P@a.T+Q
        keep=seq[:,t,6]>0
        delta=seq[keep,t,4]-x[keep,0]
        if np.any(keep):
            inc=P[keep,:,0]/(P[keep,0,0]+R)[:,None]
            x[keep]+=inc*delta[:,None]
            shocks[keep]+=.18*(np.abs(delta)-shocks[keep])
            P[keep]-=inc[:,:,None]*P[keep,0,None,:]
    return np.c_[x,P[:,0,0],P[:,1,1],shocks,seq[:,:,6].sum(1)]


def haar(seq):
    x=seq.copy()
    cols=[]
    while x.shape[1]>1:
        ev=x[:,::2]; od=x[:,1::2]
        diff=(ev-od)/np.sqrt(2)
        cols.append(diff.reshape(len(seq),-1))
        x=(ev+od)/np.sqrt(2)
    cols.append(x[:,0])
    return np.concatenate(cols,axis=1)


def shared_group(x,y,xe):
    # Simultaneous masked squared losses with shared support. It is a regression
    # estimate for availability; clamp probability after prediction for Brier.
    s=np.maximum(np.nanstd(y,axis=0),.005)
    c=np.nanmean(y,axis=0)
    z=(y-c)/s
    ok=np.isfinite(z)
    z=np.where(ok,z,0)
    pred=np.zeros((x.shape[1],3)); biases=np.zeros(3)
    norm=max(float(np.linalg.norm(x,ord=2)**2)/np.min(ok.sum(0)),1)
    step=.7/norm
    for _ in range(220):
        err=np.where(ok,x@pred+biases-z,0)/ok.sum(0)
        pred=pred-step*(x.T@err)
        biases-=step*err.sum(0)
        g=np.linalg.norm(pred,axis=1)
        pred*=np.maximum(0,1-.022*step/np.maximum(g,1e-12))[:,None]
    return (xe@pred+biases)*s+c


def fit_predict(name, tr, y, te, rows, prereg):
    rng_seed=prereg["seed"]
    x,xe=standardize(summarized(tr),summarized(te))
    if name=="latent_hmm":
        x,xe=standardize(*latent_hmm(tr,te))
    if name=="recurrent_reservoir":
        x,xe=standardize(*reservoir(tr,te,rng_seed))
    if name=="kalman_trend":
        x,xe=standardize(kalman(tr),kalman(te))
    if name=="haar_sparse":
        x,xe=standardize(haar(tr),haar(te))
    if name=="supervised_rbf":
        centers=MiniBatchKMeans(64,random_state=rng_seed,max_iter=45,batch_size=384,n_init=2).fit(x).cluster_centers_
        x=np.exp(-euclidean_distances(x,centers,squared=True)/12.)
        xe=np.exp(-euclidean_distances(xe,centers,squared=True)/12.)
    if name=="sparse_dictionary":
        dl=MiniBatchDictionaryLearning(n_components=21,alpha=.8,batch_size=384,max_iter=30,random_state=rng_seed,
                                      transform_algorithm="lasso_lars",transform_alpha=.40)
        x,xe=dl.fit_transform(x),dl.transform(xe)
    if name=="joint_group_lasso":
        pred=shared_group(x,y,xe)
    else:
        allp=[]
        ts=np.array([r.decision_time for r in rows])
        for j in range(3):
            use=np.isfinite(y[:,j]); xx=x[use]; yy=y[use,j]
            if len(yy)<120: raise ValueError("insufficient mature outcome support")
            if name in {"student_t_location","lower_expectile"}: p=student_expectile(name,xx,yy,xe)
            elif name=="signed_log_smear": p=duan(xx,yy,xe,ts[use],prereg["maturity_embargo_s"])
            elif name=="cumlogit_severity": p=ordinal(xx,yy,xe)
            elif name=="local_linear": p=local_linear(xx,yy,xe)
            elif name=="projection_pursuit": p=pursuit(xx,yy,xe)
            elif name=="pairwise_rank": p=pairwise(xx,yy,xe,rng_seed+j,ts[use],ts[0],prereg["maturity_embargo_s"])
            elif name=="matern_gp":
                ix=np.random.default_rng(rng_seed+j).choice(len(xx),min(len(xx),520),replace=False)
                p=GaussianProcessRegressor(kernel=Matern(length_scale=3.4,nu=1.5),alpha=.18,
                      normalize_y=True,optimizer=None).fit(xx[ix],yy[ix]).predict(xe)
            elif name=="haar_sparse":
                p=Lasso(alpha=.009,max_iter=550).fit(xx,yy).predict(xe)
            else:
                p=Ridge(alpha=30).fit(xx,yy).predict(xe)
            allp.append(p)
        pred=np.stack(allp,axis=1)
    pred[:,1]=pred[:,1].clip(0,1)
    return pred,[]
