"""Reproduce both paper books and prepare chronological research samples."""
from agent import Agent,Networks
from experiments import replay
from model import read
from oracle import ROOT,load,np
from strategy import FEE,FIXED,SOL
from unittest.mock import patch
from collections import defaultdict
import json

OUT=ROOT/'frontier_cache'
def build(hour):
    name=f'v2_{hour:02}'
    d=read(name)
    ticks={}
    wallets=defaultdict(list)
    for _,m,_,rows in load(ROOT/'data'/f'{name}.csv.gz',{}):
        for t,w,b,a,x,y in rows:
            ticks.setdefault((m,t),(x,y))
            if b:
                wallets[w].append((t,m,a))
    keys=[(str(d['mints'][m]),int(t)) for m,t in zip(d['m'],d['t'])]
    first=np.array([ticks[k] for k in keys])
    books={}
    for scale in [1,5]:
        net=Networks(ROOT if scale==1 else ROOT/'usd100')
        p,b=(np.concatenate(s) for s in zip(*(net.forecast(x) for x in np.array_split(d['X'],20))))
        with patch('experiments.Agent',lambda *a:Agent(*a,scale=scale)):
            books[scale]=replay(net,d,first,p,b)['orders']
        if scale==1:
            risk=p[:,90+27]
    (OUT/f'{hour}.json').write_text(json.dumps(books))
    # Mark wallet purchases by a standardized delayed copy, not wallet P&L.
    idx={k:i for i,k in enumerate(keys)}
    users=[]; ids=[]
    for w,events in wallets.items():
        for t,m,a in events:
            if (m,t) in idx:
                users.append(w)
                ids.append(idx[m,t])
    np.savez(OUT/f'{hour}.npz',X=d['X'],t=d['t'],m=d['m'],names=d['mints'],
             first=first,risk=risk,users=users,ids=ids)
    np.savez(OUT/f'tape{hour}.npz',mint=[k[0] for k in ticks],t=[k[1] for k in ticks],r=list(ticks.values()))
    print(hour,flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    for hour in range(4,15):build(hour)
