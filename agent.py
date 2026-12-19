"""One event-time policy for live paper and historical simulations. No wallet access."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from collections import defaultdict,deque
from oracle import ROOT,features,np,Q,H
from decisions import forward,review,select
from model import predict,K
from neural import buy,sell

def execution_accounting(book):
    """Report priced paper closes separately from hypothetical zero-value closes."""
    priced = [o for o in book if o['kind'] == 'SELL']
    unknown = [o for o in book if o['kind'] == 'UNKNOWN']
    known_pnl = sum((o['pnl'] for o in priced), 0.0)
    stress_writeoff = -sum((o['size'] for o in unknown), 0.0)
    reasons = defaultdict(int)
    for o in unknown:
        reasons[o.get('exit_reason') or 'not_recorded'] += 1
    return dict(priced_count=len(priced), unknown_count=len(unknown),
                cancelled_count=sum(o['kind'] == 'CANCEL' for o in book),
                known_pnl=known_pnl, stress_writeoff=stress_writeoff,
                stress_pnl=known_pnl + stress_writeoff,
                unknown_by_reason=dict(sorted(reasons.items())))

class Networks:
    def __init__(self,folder=ROOT):
        self.multi,self.entry,self.exit=[dict(np.load(folder/(name+'.npz'),allow_pickle=False))
                                         for name in ('multi','entry','exit')]
        candidate=folder/'exit60.b64'
        if os.environ.get('CENTED_EXIT60')=='1':
            import base64,io
            self.exit=dict(np.load(io.BytesIO(base64.b64decode(candidate.read_bytes(),validate=False)),allow_pickle=False))
    def forecast(self,X):
        return predict(self.multi,X),forward(self.entry,X)

class Agent:
    def __init__(self,nets,limit=None,delay=2,threshold=.10,scale=1,*,paper_policy="legacy_stress"):
        if paper_policy not in ('legacy_stress', 'strict_one_position'):
            raise ValueError(f'unknown paper policy: {paper_policy}')
        self.paper_policy=paper_policy
        self.strict=paper_policy=='strict_one_position'
        self.locked=0.
        self.unresolved=None
        self.nets=nets
        self.limit=limit
        self.delay=delay
        self.threshold=threshold
        self.start=20.*scale
        self.sizes=[q*scale for q in Q]
        self.cash=self.peak=self.start
        self.min_fill=.5
        self.percent=5
        self.drawdown=10
        self.stop_after=3
        self.paused=False
        self.losses=0
        self.dd=0.
        self.p=None
        self.book=[]
        self.windows=defaultdict(deque)
        self.n=0
        self.note='WAIT'
        self.last=None
        self.entry_wait=None
        self.events=[]
        self.trace=[]

    def close(self,t,value,status,reason=None):
        p=self.p
        pnl=value-p['size']
        if self.strict:
            if status=='SELL':
                self.cash+=value
                self.locked=0.
            else:
                self.unresolved=p
        else:
            self.cash+=pnl
        if status=='SELL' or not self.strict:
            self.peak=max(self.peak,self.cash)
            self.losses=self.losses+1 if pnl<0 else 0
        # Drawdown is separately stress-valued at zero for unresolved inventory.
        self.dd=max(self.dd,1-self.cash/self.peak)
        # The legacy P&L field is a stress loss for unpriced inventory.
        # It is never a priced receipt or a realized loss in strict paper.
        p['rec'].update(end=t,pnl=pnl,kind=status,balance=self.cash,
                        exit_reason=(reason or 'not_recorded') if status=='UNKNOWN' else 'priced',
                        proceeds=value if status=='SELL' else None)
        self.events.append([t,status,p['mint'],pnl])
        self.p=None
        self.note=status

    def entry_cap(self):
        return max(0.,min(self.cash*self.percent/100,self.cash-(1-self.drawdown/100)*self.peak,self.sizes[-1]))

    def step(self,t,quotes,X=None,pred=None,prior=None,allow=True):
        """quotes maps mint to the FIRST reserve pair. X is known at second close."""
        self.events=[]
        self.entry_wait=None
        keys=list(quotes)
        p=self.p
        if p:
            price=quotes.get(p['mint'])
            if 'qty' not in p and t>=p['due']:
                if not price or t!=p['due']:
                    p['rec'].update(kind='CANCEL',end=t,pnl=0.)
                    self.events.append([t,'CANCEL',p['mint'],0])
                    self.p=None
                    self.note='CANCEL'
                else:
                    p.update(qty=buy(p['size'],*price),buy=t)
                    if self.strict:
                        self.locked=p['size']
                        self.cash-=self.locked
                    p['rec'].update(buy=t,kind='OPEN')
                    self.events.append([t,'BUY',p['mint'],p['size']])
            elif 'exit_due' in p:
                if price and p['exit_due']<=t<=p['deadline']:
                    self.close(t,sell(p['qty'],*price),'SELL')
                elif t>=p['deadline']:
                    self.close(t,0.,'UNKNOWN',reason='quote_deadline')
            if self.p and 'qty' in p and 'exit_due' not in p:
                if price:
                    p.update(quote=price,last=t,feat=X[keys.index(p['mint'])].copy())
                age=t-p['buy']
                remaining=p['limit']-age if p['limit'] else 15
                if remaining<=0:
                    self.close(t,0.,'UNKNOWN',reason='holding_limit')
                    return
                # Beyond the training window use the oldest observed training age.
                decision=review(self.nets.exit,p['feat'],p,t,age+min(int(self.nets.exit['linear']) if self.nets.exit is not None else 15,remaining))
                p['rec']['reviews'].append(decision)
                self.note=decision['action']
                if self.note=='SELL':
                    p['exit_due']=t+1
                    p['deadline']=min(t+4,p['buy']+p['limit']) if p['limit'] else t+4
                    self.events.append([t,'EXIT_REQUEST',p['mint'],age+1])
                else:
                    self.events.append([t,'HOLD',p['mint'],age])
        if self.unresolved is not None:
            self.note='UNKNOWN'
            return
        if not keys or not allow or self.p: return
        cap=self.entry_cap()
        if self.losses>=self.stop_after or cap<self.sizes[0]:
            self.note='STOP'
            return
        if self.paused:
            self.note='PAUSE'
            return
        if pred is None:pred,prior=self.nets.forecast(X)
        args=(pred,X,prior,cap,min(15,self.limit or 15))
        a,s=select(*args,sizes=self.sizes)
        self.n+=len(keys)
        eligible=(prior[:,0]>=self.threshold)&(pred[:,3*K+1]>=self.min_fill)
        j=int(np.argmax(np.where(eligible,s,-np.inf))) if eligible.any() else int(s.argmax())
        h,q=divmod(int(a[j]),3)
        f=pred[j]
        grid=np.stack((f[:K],f[K:2*K],f[2*K:3*K]),axis=1)
        self.last=dict(t=t,mint=keys[j],entry=float(prior[j,0]),fill=float(f[3*K+1]),
            horizon=H[h],size=self.sizes[q],rank=float(s[j]) if np.isfinite(s[j]) else None,
            grid=np.rint(grid*10000).astype(int).tolist())
        if not eligible[j] or not s[j]>0:
            self.entry_wait=(t,keys[j])
            self.note='WAIT'
            return
        rec=dict(signal=t,mint=keys[j],initial=H[h],size=self.sizes[q],kind='SIGNAL',buy=None,
            end=None,pnl=None,reviews=[],forecast=self.last)
        self.book.append(rec)
        self.p=dict(mint=keys[j],size=self.sizes[q],due=t+self.delay,rec=rec,limit=self.limit)
        self.events.append([t,'SIGNAL',keys[j],self.sizes[q]])
        self.note='SIGNAL'

    def live(self,t,bucket):
        data=[]
        quotes={}
        for m,ticks in bucket.items():
            w=self.windows[m]
            w.extend(ticks)
            while w[0][0]<=t-60:w.popleft()
            data.append(features(list(w),t))
            quotes[m]=tuple(ticks[0][-2:])
        if t%60==0:
            for m in list(self.windows):
                if self.windows[m][-1][0]<=t-60:del self.windows[m]
        self.step(t,quotes,np.array(data,'f'))

    def summary(self):
        completed=[o for o in self.book if o['kind'] in ('SELL','UNKNOWN')]
        execution=execution_accounting(self.book)
        if self.strict:
            execution.update(free_cash=self.cash, locked_cost_basis=self.locked,
                             unresolved_cost_basis=self.locked if self.unresolved is not None else 0.,
                             unresolved_reason=(self.unresolved['rec']['exit_reason']
                                                if self.unresolved is not None else None))
        return dict(evaluated=self.n,signals=len(self.book),filled=len(completed),
                    missing=sum(o['kind']=='UNKNOWN' for o in completed),execution=execution,
                    wins=sum(o['pnl']>0 for o in completed),dd=self.dd,net=self.cash+self.locked-self.start,
                    changed=sum(o['reviews'][-1]['age']+1!=o['initial'] for o in completed if o['reviews']),
                    above15=sum(o['end']-o['buy']>15 for o in completed),open_order=self.p is not None or self.unresolved is not None)
