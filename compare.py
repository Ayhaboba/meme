"""Re-evaluate the frozen USD20 and retrained USD100 policies on identical snapshots."""
import json
from experiments import *
from unittest.mock import patch
import experiments

def compare_profiles():
    results={}
    for scale in [1,5]:
        nets=Networks(ROOT if scale==1 else ROOT/'usd100')
        with patch.object(experiments,'Agent',lambda *a,**kw:Agent(*a,scale=scale,**kw)):
            for hour in range(4,15):
                name=f'v2_{hour:02}'
                d=read(name)
                quotes=index_quotes(name,d)
                seq=[nets.forecast(x) for x in np.array_split(d['X'],20)]
                p,b=(np.concatenate(s) for s in zip(*seq))
                r=replay(nets,d,quotes,p,b)
                del r['orders']
                results.setdefault(str(scale*20),{})[name]=r
                print(scale,name,r,flush=True)
    (ROOT/'reports/retrained.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':compare_profiles()
