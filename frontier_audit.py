"""Fixed-entry counterfactuals. No recovery is booked into the agent."""
from frontier import *
from bisect import bisect_right

def staged(size,t,quote,mode):
    # Split the same budget. Decide at +5 and execute at +6 if quoted.
    initial=size/2 if mode=='ADD' else size
    qty=buy(initial,*quote[t])
    net=-initial
    if t+5 in quote and t+6 in quote and sell(qty,*quote[t+5])>initial:
        if mode=='ADD':
            qty+=buy(size/2,*quote[t+6])
            net-=size/2
        if mode=='PARTIAL_SELL':
            net+=sell(qty/2,*quote[t+6])
            qty/=2
    for i in range(10,14):
        if t+i in quote:return net+sell(qty,*quote[t+i])
    return net

def audit():
    books={h:json.loads((OUT/f'{h}.json').read_text()) for h in range(4,15)}
    wanted={o['mint'] for b in books.values() for orders in b.values() for o in orders if o['buy']}
    tape=defaultdict(dict)
    for h in books:
        a=np.load(OUT/f'tape{h}.npz')
        for m,t,r in zip(a['mint'].tolist(),a['t'].tolist(),a['r'].tolist()):
            if m in wanted:tape[m][t]=r
    result={}
    for scale in [1,5]:
        rng=np.random.default_rng(763)
        random=np.zeros(1000)
        totals=Counter()
        misses=[]
        for h,b in books.items():
            d=dict(np.load(OUT/f'{h}.npz'))
            lookup={(str(m),int(t)):i for i,(m,t) in enumerate(zip(d['names'][d['m']],d['t']))}
            for o in b[str(scale)]:
                if not o['buy']:continue
                m,t,size=o['mint'],o['buy'],o['size']
                ticks=tape[m]
                qty=buy(size,*ticks[t])
                totals['fills']+=1
                totals['adaptive']+=o['pnl']
                if o['kind']=='UNKNOWN':
                    times=sorted(ticks)
                    j=bisect_right(times,o['end'])
                    nxt=times[j] if j<len(times) else None
                    due=o['reviews'][-1]['t']+1
                    assert not any(i in ticks for i in range(due,o['end']+1))
                    value=sell(qty,*ticks[nxt]) if nxt else None
                    misses.append(dict(mint=m,buy=t,size=size,due=due,end=o['end'],last=times[j-1],
                        next_swap=nxt,delay=nxt-o['end'] if nxt else None,proceeds=value))
                    if nxt and nxt-o['end']<=30:totals['recovery30']+=value
                else:
                    assert abs(o['pnl']-(sell(qty,*ticks[o['end']])-size))<1e-6
                for mode in ['FULL','ADD','PARTIAL_SELL']:
                    totals[mode]+=staged(size,t,ticks,mode)
                # Same second, budget, 10s exit, predicted baseline risk +/- 10 pp.
                i=lookup[m,t-2]
                pool=[]
                for k in np.flatnonzero((d['t']==t-2)&(abs(d['risk']-d['risk'][i])<=.1)&
                                         (np.exp(d['X'][:,-4])*SOL*.001>=size)):
                    alt=str(d['names'][d['m'][k]])
                    if alt==m or (alt,t) not in lookup:continue
                    quotes={s:d['first'][lookup[alt,s]] for s in range(t,t+14) if (alt,s) in lookup}
                    pool.append(staged(size,t,quotes,'FULL'))
                if pool:
                    totals['matched']+=1
                    totals['matched_net']+=staged(size,t,ticks,'FULL')
                    random+=rng.choice(pool,len(random))
        result[scale*20]=dict(totals=totals,missing=misses,random_mean=random.mean(),
            random_p05_p95=np.quantile(random,[.05,.95]).tolist(),fraction_random_better=float((random>totals['matched_net']).mean()))
    (ROOT/'reports/frontier_audit.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':audit()
