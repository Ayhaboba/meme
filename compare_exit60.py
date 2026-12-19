"""Compare exit policies on the same recorded hours, with separate account resets."""
import json
import base64,io
from experiments import *
from unittest.mock import patch
from pathlib import Path

def run():
    report={}
    for scale in [1,5]:
        net=Networks(ROOT if scale==1 else ROOT/'usd100')
        old=net.exit
        new=dict(np.load(io.BytesIO(base64.b64decode(((ROOT if scale==1 else ROOT/'usd100')/'exit60.b64').read_bytes()))))
        for h in [4,5,6]:
            name=f'v2_{h:02}'
            d=read(name);quotes=index_quotes(name,d)
            pred,prior=(np.concatenate(s) for s in zip(*(net.forecast(x) for x in np.array_split(d['X'],20))))
            for label,model in [('old',old),('exit60',new)]:
                net.exit=model
                with patch('experiments.Agent',lambda *a:Agent(*a,scale=scale)):
                    r=replay(net,d,quotes,pred,prior,limit=60)
                r.pop('orders')
                report.setdefault(str(scale*20),{}).setdefault(name,{})[label]=r
                print(scale,name,label,r,flush=True)
    (ROOT/'reports/exit60_comparison.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
