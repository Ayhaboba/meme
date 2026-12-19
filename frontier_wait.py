"""Re-run the full decision loop while waiting longer for missing sale quotes."""
from frontier import *
from agent import Agent,Networks
from experiments import replay
from unittest.mock import patch

class Patient(Agent):
    def __init__(self,*args,extra,**kw):
        super().__init__(*args,**kw)
        self.extra=extra

    def step(self,*args,**kw):
        super().step(*args,**kw)
        if self.p and 'exit_due' in self.p and not self.limit:
            self.p['deadline']=self.p['exit_due']+3+self.extra

def run():
    report={}
    for scale in [1,5]:
        net=Networks(ROOT if scale==1 else ROOT/'usd100')
        for h in range(4,15):
            d=dict(np.load(OUT/f'{h}.npz'))
            d['mints']=d['names']
            p,b=(np.concatenate(s) for s in zip(*(net.forecast(x) for x in np.array_split(d['X'],20))))
            for wait in [0,5,30]:
                with patch('experiments.Agent',lambda *a:Patient(*a,scale=scale,extra=wait)):
                    res=replay(net,d,d['first'],p,b)
                res.pop('orders')
                report.setdefault(f'{scale*20}/{wait}',{})[h]=res
            print(scale,h,flush=True)
    (ROOT/'reports/wait.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':run()
