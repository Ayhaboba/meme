"""Chronological portfolios, signal diagnostics, matched comparisons and chart data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from model import read,decide,predict,labels,K
from oracle import ROOT,FEATURES,H,Q,np,load
import json,csv,gzip,sqlite3,zlib
from itertools import groupby

def outputs(model,d):
    return np.concatenate([predict(model,x) for x in np.array_split(d['X'],max(1,len(d['t'])//4096))])

def portfolio(d,p,threshold,max_hold=15):
    cash=peak=20.
    drawdown=losses=busy=0
    orders=[]
    indices=d['t'].argsort(kind='stable')
    for t,items in groupby(indices,key=d['t'].__getitem__):
        if t<busy: continue
        cap=min(cash*.05,cash-.9*peak,1.)
        if cap<.5 or losses>=3: break
        ids=list(items)
        a,s=decide(p[ids],d["X"][ids],cap,max_hold)
        j=s.argmax()
        if s[j]<=threshold: continue
        i=ids[j]
        h,q=divmod(int(a[j]),len(Q))
        cost=Q[q]
        delta=int(d['dt'][i,h])
        fill=bool(d['fill'][i])
        end=int(t)+(delta if delta>=0 else min(H[h]+5,max_hold+2) if fill else 2)
        busy=end
        pnl=float(d['pnl'][i,h,q])
        if fill:
            cash+=pnl
            peak=max(peak,cash)
            drawdown=max(drawdown,1-cash/peak)
            losses=losses+1 if pnl<0 else 0
        orders.append(dict(i=int(i),mint=str(d['mints'][d['m'][i]]),signal=int(t),buy=int(t)+2 if fill else None,
            end=end,kind='skip' if not fill else 'sell' if delta>=0 else 'unknown',hold=H[h],size=cost,
            pnl=pnl,score=float(s[j]),balance=cash))
    fills=[o for o in orders if o['buy']]
    return dict(signals=len(orders),fills=len(fills),wins=sum(o['pnl']>0 for o in fills),
        unknown=sum(o['kind']=='unknown' for o in fills),net=cash-20,dd=drawdown,orders=orders)

def analyze(d,p,threshold):
    pnl=d['pnl'].reshape(-1,K)
    best=pnl.argmax(1)
    ids=np.arange(len(p))
    opportunity=pnl[ids,best]>0
    a,s=decide(p,d['X'])
    candidate=s>threshold
    y=labels(d)
    m=p[:,3*K]
    r=pnl[ids,a]
    return dict(rows=len(p),entries=int(d['fill'].sum()),opportunities=int(opportunity.sum()),
        brier=float(np.mean((m-opportunity)**2)),base_brier=float(np.var(opportunity)),
        candidates=int(candidate.sum()),captured=int((candidate&opportunity).sum()),
        realized=int(((r>0)&candidate).sum()),win_by_choice=int((r>0).sum()),
        exit_hits=int(((p[:,3*K+2:3*K+2+len(H)].argmax(1)==best//3)&opportunity).sum()),
        size_hits=int(((p[:,-3:].argmax(1)==best%3)&opportunity).sum()),
        risk_brier=float(((p[:,2*K:3*K]-y[:,2*K:3*K])**2).mean()),
        returns_bins=np.histogram((pnl/np.tile(Q,len(H))).max(1),[.03,.05,.1,.2,.5,1,np.inf])[0].tolist())

def contrasts(d):
    # Within-mint, same 15s activity bin. No future-derived feature in model.
    X=d['X']
    bins=np.floor(X[:,FEATURES.index('count_15s')]*2).astype(int)
    good=d['pnl'].max((1,2))>0
    key=d['m']*100+bins
    valid=d['fill']
    n=np.bincount(key[valid&good],minlength=key.max()+1)
    c=np.bincount(key[valid&~good],minlength=len(n))
    mask=valid&(n[key]>0)&(c[key]>0)
    if not mask.any(): return dict(matched=0,features=[])
    w=np.where(good[mask],1.,-n[key[mask]]/c[key[mask]])
    a=X[mask]
    count=int((good&mask).sum())
    diff=(w@a)/count/(a.std(0)+1e-6)
    return dict(matched=count,features=[[FEATURES[i],float(diff[i])] for i in np.argsort(-abs(diff))])

def patterns(train,test):
    # Select pairs on training data only, then freeze and measure them on test.
    keys=['net_fraction_3s','change_5s','repeat_15s','largest_share_10s','buyers_7s','volatility_5s','active_10s','buy_impact_3s']
    rules=[]
    for key in keys:
        col=FEATURES.index(key)
        for side in (-1,1):
            v=float(np.quantile(train['X'][:,col],.25 if side<0 else .75))
            rules.append((key,side,v))
    def flags(d):
        return [(d['X'][:,FEATURES.index(k)]-v)*side>0 for k,side,v in rules]
    f=flags(train)
    g=flags(test)
    a=train['pnl'].max((1,2))>0
    b=test['pnl'].max((1,2))>0
    out=[]
    for i in range(len(rules)):
        for j in range(i):
            mask=f[i]&f[j]
            if mask.sum()<500: continue
            other=g[i]&g[j]
            out.append(dict(pair=[rules[i],rules[j]],train=float(a[mask].mean()),n=int(other.sum()),
                test=float(b[other].mean()) if other.any() else None))
    return sorted(out,key=lambda r:-r['train'])[:10]

def export(d,p,report,name):
    db=sqlite3.connect(ROOT/'charts.tmp')
    db.execute('DROP TABLE IF EXISTS series')
    db.execute('CREATE TABLE series(mint TEXT PRIMARY KEY, n INTEGER, trades INTEGER, data BLOB)')
    by={m:[] for m in d['mints']}
    book=report['test']['research']['orders']
    for order in book: by[order['mint']].append(order)
    a,s=decide(p,d['X'])
    pnl=d['pnl'].reshape(-1,K)
    optimal=pnl.argmax(1)
    starts=np.searchsorted(d['m'],np.arange(len(by)+1))
    addresses=dict(zip(by,range(len(by))))
    with gzip.open(ROOT/'signals.csv.gz','wt') as stream:
        writer=csv.writer(stream)
        writer.writerow(['mint','time','entry_available','oracle_hold','oracle_size','oracle_net','oracle_mae','oracle_exit','model_hold','model_size','score_usd','p_oracle','choice_net','choice_result','reason'])
        for _,mint,_,rows in load(ROOT/'data'/f'{name}.csv.gz',{}):
            if mint not in addresses: continue
            mi=addresses[mint]
            bars=[]
            for t,group in groupby(rows,key=lambda x:x[0]):
                ticks=list(group)
                prices=[x/y*1e9 for *_,x,y in ticks]
                bars.append([t,*[round(z,6) for z in (prices[0],max(prices),min(prices),prices[-1],sum(r[3] for r in ticks))]])
            points=[]
            for i in range(starts[mi],starts[mi+1]):
                t=int(d['t'][i])
                h,q=divmod(int(optimal[i]),3)
                gain=float(pnl[i,optimal[i]])
                good=gain>0
                dt=int(d['dt'][i,h])
                u,v=divmod(int(a[i]),3)
                sc=float(s[i]) if np.isfinite(s[i]) else None
                op=[H[h],Q[q],round(gain,6),round(float(d['mae'][i,h,q]),5),t+dt] if good else [0]*5
                reason='reserve' if sc is None else 'below_threshold' if sc<=report['threshold'] else 'candidate'
                res='no_entry' if not d['fill'][i] else 'unknown' if d['dt'][i,u]<0 else 'closed'
                writer.writerow([mint,t,int(d['fill'][i]),*op,H[u],Q[v],sc,float(p[i,3*K]),pnl[i,a[i]],res,reason])
                grid=np.stack([p[i,:K],p[i,K:2*K],p[i,2*K:3*K]],axis=1)
                points.append([t,*op,H[u],Q[v],round(sc,6) if sc is not None else None,round(float(p[i,3*K]),4),
                    np.rint(grid*10000).astype(int).tolist(),round(float(pnl[i,a[i]]),5),res])
            obj=dict(mint=mint,bars=bars,points=points,orders=by[mint])
            db.execute('INSERT INTO series VALUES(?,?,?,?)',(mint,len(bars),len(by[mint]),zlib.compress(json.dumps(obj,separators=(',',':')).encode(),3)))
    db.commit()
    db.close()
    (ROOT/'charts.tmp').replace(ROOT/'charts.db')

def run(name='pump'):
    model=dict(np.load(ROOT/'multi.npz'))
    v=read('earlier')
    pred=outputs(model,v)
    scores=decide(pred,v['X'])[1]
    threshold=float(np.quantile(scores[np.isfinite(scores)],.99))
    def evaluate(d,p):
        return dict(metrics=analyze(d,p,threshold),research=portfolio(d,p,threshold),strict=portfolio(d,p,0.))
    val=evaluate(v,pred)
    gate=val['strict']['fills']>=100 and val['strict']['net']>0 and val['strict']['dd']<.1
    del v,pred
    d=read(name)
    p=outputs(model,d)
    training=read('july')
    report=dict(name=name,train_rows=len(training['t']),threshold=threshold,enabled=gate,validation=val,
        test=evaluate(d,p),patterns=patterns(training,d),comparison=contrasts(d),h=H,q=Q)
    del training
    for part in ('validation','test'):
        print(part,report[part]['metrics'],flush=True)
        for k in ('strict','research'):
            print(k,{a:b for a,b in report[part][k].items() if a!='orders'},flush=True)
    (ROOT/'study.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    export(d,p,report,name)
if __name__=='__main__':
    import sys
    run(*sys.argv[1:])
