"""Generate non-overlapping hindsight trades and independent per-token replays."""
from study import *
from model import K

def path(t,dt,pnl):
    """Weighted interval scheduling. WAIT is always feasible."""
    n=len(t)
    nxt=np.searchsorted(t,t[:,None]+np.maximum(dt,1))
    value=np.zeros(n+1)
    choice=np.full(n,-1)
    best=pnl.argmax(2)
    gains=pnl.max(2)
    for i in reversed(range(n)):
        vals=gains[i]+value[nxt[i]]
        h=vals.argmax()
        if vals[h]>value[i+1] and gains[i,h]>0:
            choice[i]=h
            value[i]=vals[h]
        else:
            value[i]=value[i+1]
    i=0
    out=[]
    while i<n:
        h=choice[i]
        if h<0:
            i+=1
            continue
        out.append(dict(signal=int(t[i]),buy=int(t[i])+2,end=int(t[i]+dt[i,h]),hold=H[h],
                        pnl=float(gains[i,h]),size=Q[best[i,h]],kind='sell'))
        i=int(nxt[i,h])
    return out

def filtered(p):
    p=p.copy()
    # Gate on model outputs alone, before observing whether the order is filled.
    p[(p[:,3*K+1]<.65)|(p[:,3*K]<.5),:K]=-100
    return p

def enhance():
    s=json.loads((ROOT/'study.json').read_text())
    model=dict(np.load(ROOT/'multi.npz'))
    for split,name in [('validation','earlier'),('test',s['name'])]:
        d=read(name)
        p=outputs(model,d)
        pf=filtered(p)
        s[split]['active']=portfolio(d,pf,s['threshold'])
        print(split,{k:v for k,v in s[split]['active'].items() if k!='orders'},flush=True)
    db=sqlite3.connect(ROOT/'charts.db')
    db.execute('DROP TABLE IF EXISTS extra')
    db.execute('CREATE TABLE extra(mint TEXT PRIMARY KEY, fills INTEGER,data BLOB)')
    starts=np.searchsorted(d['m'],np.arange(len(d['mints'])+1))
    for j,m in enumerate(d['mints']):
        a,b=starts[j:j+2]
        ix=slice(a,b)
        one={k:d[k][ix] for k in ('t','X','pnl','dt','fill','m')}
        one['mints']=d['mints']
        best=path(one['t'],one['dt'],one['pnl'])
        local=portfolio(one,p[ix],0.)
        extra=dict(ideal=best,local=local['orders'])
        db.execute('INSERT INTO extra VALUES(?,?,?)',(str(m),local['fills'],zlib.compress(json.dumps(extra).encode())))
    db.commit()
    db.close()
    (ROOT/'study.json').write_text(json.dumps(s,indent=2,allow_nan=False))
if __name__=='__main__': enhance()
