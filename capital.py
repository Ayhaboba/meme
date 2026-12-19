"""Paired sizing experiment. Run after bash run.sh --study. No network or signing."""
from experiments import *
import agent
from unittest.mock import patch
from contextlib import contextmanager
import math

@contextmanager
def sizing(scale,depth):
    original=agent.select
    def select(p,X,prior,cap,limit):
        # Keep the predictor's original size classes. Enforce depth against actual dollars.
        x=X.copy()
        x[:,-4]+=math.log(depth/scale)
        return original(p,x,prior,cap,limit)
    def scaled_buy(size,x,y):return buy(size*scale,x,y)
    def scaled_sell(q,x,y):return sell(q,x,y)/scale
    with patch.object(agent,'select',select),patch.object(agent,'buy',scaled_buy),patch.object(agent,'sell',scaled_sell),patch('decisions.sell',scaled_sell):
        yield

def run():
    nets=Networks()
    accounts=[(1,1),(5,1),(5,5)]
    continuous=[Agent(nets) for _ in accounts]
    out={}
    for hour in range(4,15):
        name=f'v2_{hour:02}'
        d=read(name)
        first=index_quotes(name,d)
        p,b=(np.concatenate(seq) for seq in zip(*[nets.forecast(x) for x in np.array_split(d['X'],20)]))
        t=d['t']
        stop=int(t.max())-60
        keys=list(map(str,d['mints']))
        tape=[]
        lookup={}
        for now,it in groupby(t.argsort(kind='stable'),key=t.__getitem__):
            ids=list(it)
            q={keys[d['m'][i]]:tuple(map(float,first[i])) for i in ids}
            tape.append((int(now),q,ids))
            lookup[int(now)]=q
        out[name]={}
        for j,(scale,depth) in enumerate(accounts):
            local=Agent(nets)
            with sizing(scale,depth):
                for a in (local,continuous[j]):
                    prev=tape[0][0]-1
                    for now,q,ids in tape:
                        if a.p:
                            for k in range(prev+1,now):a.step(k,{})
                        prev=now
                        if not a.p and (now>stop or a.note=='STOP'):break
                        a.step(now,q,d['X'][ids],p[ids],b[ids],now<=stop)
                    if a.p:a.close(prev,0.,'UNKNOWN',reason='end_of_data')
            def stats(a):
                s=a.summary()
                return dict(fills=s['filled'],wins=s['wins'],missing=s['missing'],pnl=s['net']*scale,dd=s['dd'])
            out[name][str((scale,depth))]=dict(hour=stats(local),cumulative=stats(continuous[j]))
            if j==0:
                paired=[]
                for o in local.book:
                    if o['buy'] is None:continue
                    size=o['size']*5
                    qty=buy(size,*lookup[o['buy']][o['mint']])
                    value=0 if o['kind']=='UNKNOWN' else sell(qty,*lookup[o['end']][o['mint']])
                    paired.append(value-size)
                out[name]['same_entries_x5']=sum(paired)
        print(name,out[name],flush=True)
        (ROOT/'reports/capital.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
