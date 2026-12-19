"""One-step-ahead calibration of fill probability, with delayed supervision."""
from collections import defaultdict
class Shadow:
    def __init__(self):
        self.bins=[[0,0] for _ in range(10)]
        self.wait=defaultdict(list)
        self.n=0
        self.original=self.adjusted=0.
    def forecast(self,t,m,p):
        b=min(9,int(p*10))
        total,hits=self.bins[b]
        estimate=(hits+40*p)/(total+40)
        self.wait[t+2].append((m,p,estimate,b))
        return estimate
    def observe(self,t,active):
        for m,p,c,b in self.wait.pop(t,[]):
            hit=m in active
            self.n+=1
            self.bins[b][0]+=1
            self.bins[b][1]+=hit
            self.original+=(hit-p)**2
            self.adjusted+=(hit-c)**2
    def report(self):
        return dict(n=self.n,base=self.original/max(1,self.n),shadow=self.adjusted/max(1,self.n))
