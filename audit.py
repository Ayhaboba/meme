"""Portfolio continuity, matched random entries, repeat-wallet hypothesis and local chart samples."""
from experiments import *
from calibration import Shadow
from oracle import load
from collections import defaultdict
from pathlib import Path
import gzip

def audit(name,net,state):
    d=read(name)
    first=index_quotes(name,d)
    f=[net.forecast(x) for x in np.array_split(d['X'],20)]
    p,b=(np.concatenate(seq) for seq in zip(*f))
    t=d['t']
    m=d['m']
    _,score=__import__('decisions').select(p,d['X'],b,1.,15)
    score=np.where(np.isfinite(score),score,-100)
    rng=np.random.default_rng(42)
    shadow=Shadow()
    groups=defaultdict(list)
    prev=int(t.min())-1
    sample=[]
    for now,it in groupby(t.argsort(kind='stable'),key=t.__getitem__):
        now=int(now)
        ids=list(it)
        for k in range(prev+1,now):
            shadow.observe(k,())
            if state.p:state.step(k,{})
        prev=now
        shadow.observe(now,set(m[ids]))
        j=ids[score[ids].argmax()]
        shadow.forecast(now,m[j],float(p[j,3*K+1]))
        if len(ids)>1:
            sample.append((j,int(rng.choice(ids))))
        if state.p or (state.note!='STOP' and now<=t.max()-60):
            q={str(d['mints'][m[i]]):tuple(map(float,first[i])) for i in ids}
            state.step(now,q,d['X'][ids],p[ids],b[ids],now<=t.max()-60)
    if state.p:state.close(prev,0,'UNKNOWN',reason='end_of_data')
    # Research-only overlapping independent entries are never a portfolio.
    def stats(i):
        return dict(n=len(i),fills=int(d['fill'][i].sum()),wins=int((d['pnl'][i,4,1]>0).sum()),
            pnl_per_attempt=float(d['pnl'][i,4,1].mean()),missing=int(((d['dt'][i,4]<0)&d['fill'][i]).sum()))
    picked,random=np.array(sample).T
    repeat=d['X'][:,FEATURES.index('repeat_15s')]
    count=d['X'][:,FEATURES.index('count_15s')]
    active=count>=np.log(9)-1e-6
    result=dict(ranked=stats(picked),random=stats(random),shadow=shadow.report(),
        repeat=stats(np.flatnonzero(active&(repeat>=.5))),diverse=stats(np.flatnonzero(active&(repeat<.5))))
    orders=json.loads((ROOT/'reports'/f'{name}.json').read_text())
    for o in orders:groups[o['mint']].append(o)
    for _,mint,_,rows in load(ROOT/'data'/f'{name}.csv.gz',{}):
        if mint not in groups:continue
        points=[]
        for k,g in groupby(rows,key=lambda r:r[0]):
            ticks=list(g)
            prices=[r[-2]/r[-1]*1e9 for r in ticks]
            points.append([k,prices[-1],prices[0],max(prices),min(prices),sum(r[3] for r in ticks)])
        for o in groups[mint]:
            o['points']=[r for r in points if o['signal']-40<=r[0]<=o['end']+20]
    return result,orders

if __name__=='__main__':
    nets=Networks()
    state=Agent(nets)
    out={}
    charts=[]
    for hour in range(4,15):
        name=f'v2_{hour:02}'
        out[name],orders=audit(name,nets,state)
        charts.extend(orders)
        print(name,state.summary(),flush=True)
    (ROOT/'reports/audit.json').write_text(json.dumps(dict(hours=out,single_account=state.summary()),indent=2))
    with gzip.open(ROOT/'reports/examples.json.gz','wt') as f:json.dump(charts,f,separators=(',',':'),allow_nan=False)
