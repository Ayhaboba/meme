"""Observed buy to next sell, equal USD notional, no assumption of full wallet history."""
from frontier import *
from oracle import load
from itertools import groupby

def run():
    hist=defaultdict(lambda:[0,0.])
    result={}
    for h in range(4,15):
        changes=[]
        groups=defaultdict(list)
        for _,m,_,rows in load(ROOT/'data'/f'v2_{h:02}.csv.gz',{}):
            inventory={}
            for t,w,b,a,x,y in rows:
                if b:
                    inventory.setdefault(w,(t,buy(1,x,y)))
                elif w in inventory:
                    start,qty=inventory.pop(w)
                    if t<=start:continue
                    value=sell(qty,x,y)-1
                    n,total=hist[w]
                    label='cold' if n<5 else 'positive' if total>0 else 'negative'
                    groups[label].append([value,t-start])
                    changes.append((w,value))
            groups['open'].append(len(inventory))
        for w,v in changes:
            hist[w][0]+=1
            hist[w][1]+=v
        row=dict(open_cycles=sum(groups.pop('open')))
        for label,pairs in groups.items():
            r,t=np.array(pairs).T
            row[label]=dict(**stats(r),median_seconds=float(np.median(t)))
        result[h]=row
    (ROOT/'reports/cycles.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':run()
