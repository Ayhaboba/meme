"""Frozen decisions. No capital reset inside a window. All timestamps UTC."""
from agent import Agent,Networks
from model import read,K
from decisions import index_quotes
from prepare import WINDOWS
from oracle import ROOT,FEATURES,np,Q
from neural import buy,sell
from itertools import groupby
import json

def replay(net,d,first,p,b,delay=2,limit=None,threshold=.1):
    a=Agent(net,limit,delay,threshold)
    t=d['t']
    m=d['m']
    groups=groupby(t.argsort(kind='stable'),key=t.__getitem__)
    prev=int(t.min())-1
    stop=int(t.max())-60
    for now,ix in groups:
        now=int(now)
        if a.p:
            for k in range(prev+1,now):
                a.step(k,{})
                if not a.p:break
        prev=now
        ids=list(ix)
        if now>stop and not a.p:break
        if a.note=='STOP':break
        quotes={str(d['mints'][m[i]]):tuple(map(float,first[i])) for i in ids}
        a.step(now,quotes,d['X'][ids],p[ids],b[ids],now<=stop)
    if a.p and 'qty' in a.p:a.close(prev,0.,'UNKNOWN',reason='end_of_data')
    report=a.summary()
    report['orders']=a.book
    return report

def compare(book,d,first):
    # Same purchases, no compounding or portfolio contention for the alternatives.
    lookup={(str(d['mints'][m]),int(t)):tuple(r) for m,t,r in zip(d['m'],d['t'],first)}
    result=dict(adaptive=0.,initial=0.,fixed5=0.,fixed10=0.,oracle15=0.)
    for o in book:
        if not o['buy']:continue
        def value(h):
            for i in range(h,min(h+4,16)):
                r=lookup.get((o['mint'],o['buy']+i))
                if r:return sell(qty,*r)-o['size']
            return -o['size']
        qty=buy(o['size'],*lookup[o['mint'],o['buy']])
        alternatives=dict(adaptive=o['pnl'],initial=value(o['initial']),fixed5=value(5),
            fixed10=value(10),oracle15=max(value(h) for h in range(1,16)))
        o['alternatives']=alternatives
        for key,v in alternatives.items():result[key]+=v
    return result

def reverse(d):
    # Fixed $0.75. Never treat unfilled entries as flat controls.
    r=d['pnl'][:,:,1].max(1)/.75
    fill=d['fill']
    bins=[.03,.05,.1,.2,.5,1.,np.inf]
    X=d['X']
    key=d['m']*100+(2*X[:,FEATURES.index('count_15s')]).astype(int)
    control=fill&(r<=0)
    n=np.bincount(key[control],minlength=int(key.max()+1))
    out=[]
    for lo,hi in zip(bins,bins[1:]):
        positive=fill&(r>=lo)&(r<hi)
        hit=positive&(n[key]>0)
        row=dict(minimum=lo,count=int(positive.sum()),matched=int(hit.sum()),differences={})
        if hit.any():
            cnt=np.bincount(key[hit],minlength=len(n))
            weights=cnt[key[control]]/n[key[control]]
            diff=X[hit].mean(0)-weights@X[control]/hit.sum()
            row['differences']=dict(zip(FEATURES,map(float,diff)))
        out.append(row)
    return out

def run(name,net):
    d=read(name)
    first=index_quotes(name,d)
    f=[net.forecast(x) for x in np.array_split(d['X'],20)]
    p,b=(np.concatenate(seq) for seq in zip(*f))
    scores={}
    for label,delay,limit,threshold in [('rolling',2,None,.1),('hard15',2,15,.1),('late',3,None,.1),('noPriorGate',2,None,0.)]:
        res=replay(net,d,first,p,b,delay,limit,threshold)
        book=res.pop('orders')
        print(name,label,res,flush=True)
        scores[label]=res
        if label=='rolling':
            res['same_entries']=compare(book,d,first)
            (ROOT/'reports'/f'{name}.json').write_text(json.dumps(book,allow_nan=False))
    scores['reverse']=reverse(d)
    scores['rows']=len(p)
    scores['available']=int(d['fill'].sum())
    scores['fill_brier']=float(np.mean((d['fill']-p[:,3*K+1])**2))
    scores['constant_brier']=float(np.mean((d['fill']-260531/388353)**2))
    return scores

if __name__=='__main__':
    (ROOT/'reports').mkdir(exist_ok=True)
    net=Networks()
    output={name:run(name,net) for name in WINDOWS}
    (ROOT/'reports/summary.json').write_text(json.dumps(output,indent=2,allow_nan=False))
