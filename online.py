"""Chronological online policy. Feed one completed second at a time."""
from collections import defaultdict,deque
from math import log,exp,sqrt,ceil
from random import Random
from methods import regression
from strategy import SIZE,SOL,START,FEE,FIXED,LIMIT


class Policy:
    def __init__(self,benchmark,hold):
        self.benchmark=benchmark
        self.hold=hold
        self.rng=Random(76)
        self.windows=defaultdict(deque)
        self.locked=set()
        self.pending=None
        self.values=[0.]*4
        self.counts=[0]*4
        self.cash=self.peak=START
        self.orders=[]
        self.drawdown=0.

    def finish(self,t,proceeds,reason):
        order=self.pending
        pnl=proceeds-SIZE
        self.cash+=pnl
        self.peak=max(self.peak,self.cash)
        self.drawdown=max(self.drawdown,1-self.cash/self.peak)
        arm=order['arm']
        self.counts[arm]+=1
        self.values[arm]+=.15*(pnl-self.values[arm])
        self.orders.append([t,order['mint'],arm,pnl,self.cash,order['choices'],reason])
        if reason!='zero':
            self.locked.add(order['mint'])
        self.pending=None

    def step(self,t,events):
        # Orders already placed use the first available quote before this second's signals.
        p=self.pending
        if p:
            quote=events.get(p['mint'],[])
            if 'qty' not in p:
                if quote:
                    x,y=quote[0][-2:]
                    spend=(SIZE/SOL-FIXED)/(1+FEE)
                    p['qty']=y*spend/(x+spend)*.9975
                    p['end']=t+p['duration']
                    p['reason']='clock'
                elif t>=p['due']+1:
                    self.pending=None
            elif t>=p['end']:
                if quote:
                    x,y=quote[0][-2:]
                    value=x*p['qty']/(y+p['qty'])*(1-FEE)*.9975
                    self.finish(t,max(0,(value-FIXED)*SOL),p['reason'])
                else:
                    self.finish(t,0.,'unknown')
        candidates=[]
        for mint,ticks in events.items():
            window=self.windows[mint]
            for ts,w,buy,amount,x,y in ticks:
                window.append((t,w,buy,amount,log(x/y)))
            while window and window[0][0]<t-14:
                window.popleft()
            if self.pending and self.pending['mint']==mint and 'qty' in self.pending:
                if window[-1][-1]>=self.pending['level'] and self.pending['end']>t+1:
                    self.pending.update(end=t+1,reason='zero')
            if len(window)<5 or window[0][0]>t-12:
                continue
            prices={v[0]:v[-1] for v in window}
            path=[]
            current=window[0][-1]
            for second in range(t-14,t+1):
                current=prices.get(second,current)
                path.append(current)
            _,residual=regression(self.benchmark,path)
            std=sqrt(sum(v*v for v in residual)/len(path))
            if std<1e-8:
                continue
            z=residual[-1]/std
            if abs(z)<1:
                self.locked.discard(mint)
            if self.pending or mint in self.locked or z>=-1:
                continue
            rho,_=regression(residual[:-1],residual[1:])
            if not 0<rho<1:
                continue
            half=-log(2)/log(rho)
            if half>60:
                continue
            breadth=len({w for _,w,b,_,_ in window if b and w})
            flow=sum(v if b else -v for _,_,b,v,_ in window)
            arm=2*int(breadth>=5)+int(flow>0)
            candidates.append(dict(mint=mint,level=current-residual[-1],arm=arm,
                                   duration=min(self.hold,max(1,ceil(2*half))),z=z))
        if candidates and self.cash-SIZE>=self.peak*(1-LIMIT):
            def utility(c):
                k=c['arm']
                return self.values[k]+.05/sqrt(1+self.counts[k]),-c['z']
            pick=self.rng.choice(candidates) if self.rng.random()<.2 else max(candidates,key=utility)
            self.pending=dict(**pick,due=t+1,choices=len(candidates))


def replay(test,train,hold):
    from methods import trajectory
    from statistics import fmean
    profiles=[row[0] for a in train if (row:=trajectory(a))]
    policy=Policy(list(map(fmean,zip(*profiles))),hold)
    buckets=defaultdict(lambda:defaultdict(list))
    for _,mint,_,tape in test:
        for tick in tape:
            buckets[tick[0]][mint].append(tick)
    for t in range(min(buckets),max(buckets)+1):
        policy.step(t,buckets.pop(t,{}))
    if policy.pending and 'qty' in policy.pending:
        policy.finish(t,0.,'end')
    return dict(profile=policy.benchmark,counts=policy.counts,estimates=policy.values,net=policy.cash-START,
                dd=policy.drawdown,orders=policy.orders)
