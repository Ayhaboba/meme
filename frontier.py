"""Offline walk-forward challenger. No exchange or production writes."""
from frontier_data import OUT,ROOT,np,json,defaultdict,SOL,FIXED,FEE
from decisions import train,forward
from neural import buy,sell
from oracle import FEATURES
from collections import Counter
H=[10,30,60]
Q=np.array([.5,.75,1.])
def positions(m,t,r,delay=2):
    key=m.astype('int64')*10000+(t-t.min())
    assert (np.diff(key)>0).all()
    def locate(delta,grace):
        j=np.minimum(key.searchsorted(key+delta),len(t)-1)
        return j,(key[j]>=key+delta)&(key[j]<=key+delta+grace)
    e,fill=locate(delay,0)
    x,y=r.T
    s=(Q/SOL-FIXED)/(1+FEE)
    qty=y[e,None]*s/(x[e,None]+s)*.9975
    results=[]; missing=[]
    for h in H:
        z,ok=locate(delay+h,3)
        v=x[z,None]*qty/(y[z,None]+qty)*(1-FEE)*.9975
        results.append(np.where(ok[:,None],np.maximum(0,(v-FIXED)*SOL)/Q-1,-1))
        missing.append(~ok)
    return fill,np.stack(results,1),np.stack(missing,1)

def stats(a):
    a=np.asarray(a)
    if not len(a):return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),win=float((a>0).mean()),
                big=float((a>=.2).mean()),loss10=float((a<=-.1).mean()),p05=float(np.quantile(a,.05)))

def rules(x):
    for f in ['buyers_15s','net_fraction_5s','change_5s','repeat_15s','largest_share_15s','active_15s']:
        v=x[:,FEATURES.index(f)]
        for threshold in {'buyers_15s':[5,15],'change_5s':[0,.1],'net_fraction_5s':[0,.5]}.get(f,[.3,.7]):
            yield f+'>'+str(threshold),v>threshold
            yield f+'<='+str(threshold),v<=threshold

def walk():
    history=defaultdict(lambda:[0,0.])
    prev=None
    champion=None
    report={}
    for hour in range(4,15):
        d=dict(np.load(OUT/f'{hour}.npz'))
        t=d['t']; x=d['X']
        fill,r,miss=positions(d['m'],t,d['first'])
        valid=t<=t.max()-66
        good=valid&fill
        ret=r[:,0,0]
        groups=defaultdict(set)
        for w,i in zip(d['users'].tolist(),d['ids']):
            if history[w][0]>=5:
                groups['positive' if history[w][1]>0 else 'negative'].add(i)
        row=dict(wallets={},baseline=stats(ret[good]))
        for label,ids in groups.items():
            row['wallets'][label]=stats([ret[i] for i in ids if good[i]])
        for w,i in zip(d['users'].tolist(),d['ids']):
            if good[i]:
                history[w][0]+=1
                history[w][1]+=ret[i]
        if prev is not None:
            X,Y,chosen=prev
            candidate=train(X,Y,9)
            # Evaluate the previous hour's selected rules on a later hour.
            masks=dict(rules(x))
            row['rules']={str(h):[name,stats(r[good&masks[name],j,0])] for j,(h,name) in enumerate(zip(H,chosen))}
            target=labels(r[good],miss[good])
            def evaluate(net):
                p=forward(net,x[good])
                out={}
                for j,h in enumerate(H):
                    k=j*3
                    sel=(p[:,k]>0)&(p[:,18+k]<.25)
                    out[h]=dict(brier=float(((p[:,9+k]-target[:,9+k])**2).mean()),
                                selected=stats(r[good,j,0][sel]),missing=float(miss[good,j].mean()))
                return float(np.mean((p-target)**2)),out
            loss,row['candidate']=evaluate(candidate)
            row['loss']=loss
            row['prior_loss']=evaluate(champion)[0] if champion else None
            if champion is None or loss<row['prior_loss']:
                champion=candidate
                row['shadow_updated']=True
                np.savez(OUT/'rolling.npz',**candidate)
        chosen=[]
        for j in range(3):
            scores=[(r[good&mask,j,0].mean(),name) for name,mask in rules(x) if (good&mask).sum()>=500]
            chosen.append(max(scores)[1])
        prev=x[good],labels(r[good],miss[good]),chosen
        report[hour]=row
        print(hour,flush=True)
        (ROOT/'reports/rolling.json').write_text(json.dumps(report,indent=2,allow_nan=False))

def labels(r,miss):
    return np.column_stack([np.minimum(r,1).reshape(-1,9),(r>0).reshape(-1,9),
        (r<=-.1).reshape(-1,9),np.repeat(miss,3,axis=1)]).astype('f')
if __name__=='__main__':walk()
