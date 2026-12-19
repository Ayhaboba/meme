"""Train shadow 60-second liquidation models with chronological holdout."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json
import base64
from pathlib import Path
import numpy as np
from model import read
from decisions import index_quotes,train,forward
from strategy import SOL,FEE,FIXED
from oracle import ROOT

def samples(name,sizes,limit=200000,seed=50):
    d=read(name); first=index_quotes(name,d); t=d['t']; m=d['m']
    key=m.astype('int64')*10**10+t
    rng=np.random.default_rng(seed)
    base=np.flatnonzero(d['fill'] & (t<=t.max()-66))
    base=rng.choice(base,min(len(base),limit),replace=False)
    age=rng.integers(0,60,len(base)); cost=rng.choice(sizes,len(base))
    entry=key.searchsorted(key[base]+2)
    pos=key.searchsorted(key[base]+2+age,'right')-1
    valid=(m[pos]==m[base]) & (t[pos]>=t[entry])
    base,age,cost,entry,pos=[v[valid] for v in (base,age,cost,entry,pos)]
    x,y=first[entry].T; spend=(cost/SOL-FIXED)/(1+FEE)
    qty=y*spend/(x+spend)*.9975
    x,y=first[pos].T
    mark=np.maximum(0,(x*qty/(y+qty)*(1-FEE)*.9975-FIXED)*SOL)/cost-1
    X=np.column_stack([d['X'][pos],cost,age,60-age,t[entry]+age-t[pos],np.clip(mark,-1,2)]).astype('f')
    offsets=np.arange(1,61)
    targets=key[entry,None]+age[:,None]+offsets
    idx=np.minimum(key.searchsorted(targets),len(key)-1)
    known=(key[idx]>=targets)&(key[idx]<=targets+3)&(age[:,None]+offsets<=60)
    x,y=first[idx].transpose(2,0,1)
    proceeds=np.maximum(0,(x*qty[:,None]/(y+qty[:,None])*(1-FEE)*.9975-FIXED)*SOL)
    r=np.where(known,proceeds/cost[:,None]-1,-1)
    valid=(age[:,None]+offsets<=60)
    best=np.where(valid,r,-np.inf).argmax(1)
    Y=np.column_stack([np.minimum(r,1),r>0,r<=-.10,best==0]).astype('f')
    mask=np.column_stack([valid,valid,valid,np.ones(len(age))*3]).astype('f')
    return X,Y,mask,known

def run():
    result={}
    for scale in (1,5):
        sizes=np.array([.5,.75,1.])*scale
        X,Y,mask,_=samples('july',sizes)
        net=train(X,Y,60,mask)
        path=ROOT/('exit60.npz' if scale==1 else 'usd100/exit60.npz')
        np.savez(path,**net)
        path.with_suffix('.b64').write_text(base64.b64encode(path.read_bytes()).decode()+'\n')
        out={}
        for name in ('v2_04','v2_05','v2_06'):
            x,y,valid,known=samples(name,sizes,limit=15000,seed=32)
            pred=forward(net,x)
            by={}
            for i in [0,4,14,29,59]:
                take=valid[:,i].astype(bool)
                by[str(i+1)]=dict(n=int(take.sum()),unknown=float((~known[:,i])[take].mean()),return_mae=float(np.abs(pred[take,i]-y[take,i]).mean()),brier=float(((pred[take,60+i]-y[take,60+i])**2).mean()))
            out[name]=by
        result[str(20*scale)]={'train_states':len(X),'holdout':out}
    (ROOT/'reports/exit60.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
