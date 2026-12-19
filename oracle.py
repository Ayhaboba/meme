"""One row per active second. No future inputs in features()."""
from pathlib import Path
import numpy as np
from strategy import load,SOL,FIXED,FEE
ROOT=Path(__file__).resolve().parent
H=list(range(1,16))
Q=[.5,.75,1.]
W=[1,3,5,7,10,15,30,60]
NAMES=['count','volume','buy_share','net_fraction','buyers','sellers','repeat','largest_share','active','change','range','from_high','volatility','mean_size','buy_impact','sell_impact']
FEATURES=[f'{name}_{w}s' for w in W for name in NAMES]+['log_reserve','last_buy','last_size','gap']
def features(rows,t):
    from math import log,sqrt
    n=buys=vol=bvol=big=active=variance=up=down=0
    buyers=set()
    sellers=set()
    last=rows[-1]
    close=hi=lo=price=log(last[4]/last[5])
    prev=None
    j=len(rows)-1
    out=[]
    for w in W:
        while j>=0 and rows[j][0]>t-w:
            ts,user,b,a,x,y=rows[j]
            p=log(x/y)
            if prev is not None:
                delta=price-p
                variance+=delta*delta
                if rows[j+1][2]: up+=delta
                else: down-=delta
            active+=ts!=prev
            prev=ts
            price=p
            hi=max(hi,p)
            lo=min(lo,p)
            n+=1
            buys+=b
            vol+=a
            bvol+=a*b
            big=max(big,a)
            (buyers if b else sellers).add(user)
            j-=1
        v=max(vol,1e-10)
        out.extend((log(1+n),log(1+vol),buys/n,(2*bvol-vol)/v,len(buyers),len(sellers),
                    1-len(buyers|sellers)/n,big/v,active/w,close-price,hi-lo,close-hi,
                    sqrt(variance/n),vol/n,up/max(.01,bvol),down/max(.01,vol-bvol)))
    return out+[log(last[4]),float(last[2]),last[3],min(60,t-rows[-2][0]) if len(rows)>1 else 60]

def actions(t,x,y):
    # First swap at t+2, then first swap within [entry+h, entry+h+3].
    def locate(target,grace):
        idx=np.minimum(t.searchsorted(target),len(t)-1)
        return idx,(t[idx]>=target)&(t[idx]<=target+grace)
    e,filled=locate(t+2,0)
    target=t[:,None]+2+np.array(H)
    z,known=locate(target,np.minimum(3,max(H)-np.array(H)))
    known &= filled[:,None]
    s=(np.array(Q)/SOL-FIXED)/(1+FEE)
    qty=y[e,None]*s/(x[e,None]+s)*.9975
    def proceeds(i):
        return np.maximum(0,(x[i,None]*qty/(y[i,None]+qty)*(1-FEE)*.9975-FIXED)*SOL)
    value=x[z,None]*qty[:,None,:]/(y[z,None]+qty[:,None,:])*(1-FEE)*.9975
    pnl=np.where(known[:,:,None],np.maximum(0,(value-FIXED)*SOL),0)-Q
    pnl[~filled]=0
    # Worst observed liquidation return between buy and first executable exit.
    low=proceeds(e)
    adverse=[]
    cursor=e.copy()
    for k in range(len(H)):
        while np.any(cursor<z[:,k]):
            cursor=np.minimum(cursor+1,z[:,k])
            low=np.minimum(low,proceeds(cursor))
        adverse.append(np.where(known[:,k,None],low/Q-1,-1))
    return filled,np.where(known,t[z]-t[:,None],-1),pnl,np.minimum(0,np.stack(adverse,1))

def build(name):
    from itertools import groupby
    from array import array
    from collections import deque
    tapes=load(ROOT/'data'/f'{name}.csv.gz',{})
    cutoff=max(a[-1][0] for *_,a in tapes)-max(H)-2
    buf=array('f')
    chunks=[]
    mints=[]
    for _,m,_,rows in tapes:
        if len(rows)<2: continue
        assert all(a[0]<=b[0] for a,b in zip(rows,rows[1:]))
        groups=[(t,list(g)) for t,g in groupby(rows,key=lambda a:a[0])]
        t=np.array([v[0] for v in groups])
        n=t.searchsorted(cutoff,side='right')
        if not n: continue
        x,y=np.array([g[0][-2:] for _,g in groups]).T
        fill,dt,pnl,mae=actions(t,x,y)
        window=deque()
        for ts,g in groups[:n]:
            window.extend(g)
            while window[0][0]<=ts-60: window.popleft()
            buf.extend(features(list(window),ts))
        chunks.append((np.full(n,len(mints),dtype='i'),t[:n],fill[:n],dt[:n].astype('i1'),pnl[:n].astype('f'),mae[:n].astype('f')))
        mints.append(m)
    del tapes
    a=dict(zip(['m','t','fill','dt','pnl','mae'],map(np.concatenate,zip(*chunks))))
    a['X']=np.frombuffer(buf,dtype='f').reshape(-1,len(FEATURES))
    a['mints']=np.array(mints)
    print(name,len(a['t']),a['fill'].sum(),flush=True)
    np.savez(ROOT/f'{name}.cache.npz',**a)
if __name__=='__main__':
    import sys
    build(sys.argv[1])
