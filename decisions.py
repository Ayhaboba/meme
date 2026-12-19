"""Learn an entry policy from non-overlapping Oracle labels and a state-dependent liquidation policy."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from oracle import ROOT,load,np,Q,H,SOL,FIXED,FEE
from model import K,read,decide
from neural import buy,sell

def forward(net,x):
    h=np.clip((x-net['mean'])/net['std'],-5,5)
    for i in range(3):
        h=np.tanh(h@net[f'w{i}']+net[f'b{i}'])
    z=h@net['w3']+net['b3']
    k=int(net['linear'])
    z[:,k:]=1/(1+np.exp(-np.clip(z[:,k:],-25,25)))
    return z

def train(x,y,linear,mask=None):
    rng=np.random.default_rng(763)
    net=dict(mean=x.mean(0,dtype='d').astype('f'),std=x.std(0,dtype='d').astype('f')+1e-5,linear=linear)
    x=np.clip((x-net['mean'])/net['std'],-5,5)
    dims=[x.shape[1],64,32,16,y.shape[1]]
    for i,(a,b) in enumerate(zip(dims,dims[1:])):
        net[f'w{i}']=rng.normal(0,1/np.sqrt(a),(a,b)).astype('f')
        net[f'b{i}']=np.zeros(b,'f')
    m,v={},{}
    step=0
    for epoch in range(7):
        for ids in np.array_split(rng.permutation(len(x)),max(1,len(x)//512)):
            step+=1
            layers=[x[ids]]
            for i in range(4):
                z=layers[-1]@net[f'w{i}']+net[f'b{i}']
                if i<3: layers.append(np.tanh(z))
            z[:,linear:]=1/(1+np.exp(-np.clip(z[:,linear:],-25,25)))
            grad=(z-y[ids])/len(ids)
            if mask is not None: grad*=mask[ids]
            grad[:,:linear]*=4
            for i in reversed(range(4)):
                w=f'w{i}'
                prev=grad@net[w].T*(1-layers[i]**2) if i else None
                for key,g in ((w,layers[i].T@grad),(f'b{i}',grad.sum(0))):
                    m[key]=.9*m.get(key,0)+.1*g
                    v[key]=.999*v.get(key,0)+.001*g*g
                    net[key]-=.001*m[key]/(1-.9**step)/(np.sqrt(v[key]/(1-.999**step))+1e-8)
                grad=prev
        print('epoch',epoch+1,flush=True)
    return net

def index_quotes(name,d):
    from itertools import groupby
    idx={m:i for i,m in enumerate(d['mints'])}
    starts=np.searchsorted(d['m'],np.arange(len(idx)+1))
    first=np.zeros((len(d['t']),2))
    for _,m,_,rows in load(ROOT/'data'/f'{name}.csv.gz',{}):
        if m not in idx: continue
        j=idx[m]
        for i,(t,g) in enumerate(groupby(rows,key=lambda a:a[0]),starts[j]):
            if i>=starts[j+1]: break
            assert d['t'][i]==t
            first[i]=next(g)[-2:]
    assert (first>0).all()
    return first

def entry_labels(d):
    from enhance import path
    y=np.zeros((len(d['t']),4),'f')
    starts=np.searchsorted(d['m'],np.arange(len(d['mints'])+1))
    for a,b in zip(starts,starts[1:]):
        t=d['t'][a:b]
        for order in path(t,d['dt'][a:b],d['pnl'][a:b]):
            i=a+t.searchsorted(order['signal'])
            y[i,0]=1
            y[i,1+Q.index(order['size'])]=1
    return y

def exit_samples(d,first):
    rng=np.random.default_rng(165)
    t=d['t']
    m=d['m']
    # Use state at purchase and one randomly sampled later state per filled order.
    base=np.flatnonzero(d['fill'])
    ids=np.tile(base,2)
    age=np.r_[np.zeros(len(base),int),rng.integers(1,15,len(base))]
    key=m.astype('int64')*10**10+t
    e=key.searchsorted(key[ids]+2)
    pos=key.searchsorted(key[ids]+2+age,'right')-1
    # Do not train on truncated feature tails.
    end=t[ids]+17
    ok=end<=t.max()
    ids,age,e,pos=[a[ok] for a in (ids,age,e,pos)]
    q=rng.integers(0,len(Q),len(ids))
    cost=np.asarray(Q)[q]
    x,y=first[e].T
    spend=(cost/SOL-FIXED)/(1+FEE)
    qty=y*spend/(x+spend)*.9975
    x,y=first[pos].T
    mark=np.maximum(0,(x*qty/(y+qty)*(1-FEE)*.9975-FIXED)*SOL)/cost-1
    limit=np.where((age<10)&(rng.random(len(ids))<.3),10,15)
    data=np.column_stack([d['X'][pos],cost,age,limit-age,t[e]+age-t[pos],np.clip(mark,-1,2)]).astype('f')
    horizon=age[:,None]+np.arange(15)
    valid=horizon<limit[:,None]
    col=horizon.clip(max=14)
    dt=d['dt'][ids[:,None],col]
    r=d['pnl'][ids[:,None],col,q[:,None]]/cost[:,None]
    r=np.where((dt<0)|(dt>limit[:,None]+2),-1,r)
    best=np.where(valid,r,-np.inf).argmax(1)
    y=np.column_stack([np.minimum(r,1),r>0,r<=-.10,best==0]).astype('f')
    mask=np.column_stack([valid,valid,valid,np.ones(len(ids))*3]).astype('f')
    return data,y,mask

def select(p,X,prior,cap,limit,sizes=Q):
    # Oracle entry and size probabilities, expected dollar result and downside.
    q=np.tile(np.float32(sizes),len(H))
    permitted=q<=np.minimum(cap,np.exp(X[:,-4])*SOL*.001)[:,None]
    permitted[:,limit*len(Q):]=False
    score=(p[:,:K]-.05*p[:,2*K:3*K])*q
    sizes=prior[:,1:]
    preference=sizes/np.maximum(sizes.sum(1,keepdims=True),1e-7)
    utility=score*(1+np.tile(preference,(1,15))*.25)
    utility=np.where(permitted,utility,-np.inf)
    a=utility.argmax(1)
    idx=np.arange(len(a))
    rank=utility[idx,a]*np.maximum(prior[:,0],1e-7)
    return a,rank

def review(net,feat,order,t,limit):
    age=t-order['buy']
    remaining=limit-age
    if remaining<=0: raise ValueError('review after expiry')
    mark=sell(order['qty'],*order['quote'])/order['size']-1
    horizon=int(net['linear'])
    remaining=min(remaining,horizon)
    state=np.r_[feat,order['size'],min(age,horizon-1),remaining,t-order['last'],np.clip(mark,-1,2)].astype('f')
    result=forward(net,state[None,:])[0]
    ev,win,risk=[result[i:i+remaining] for i in (0,horizon,2*horizon)]
    benefit=ev-.05*risk
    best=int(np.argmax(benefit))
    action='SELL' if best==0 or remaining==1 or result[-1]>=.5 else 'HOLD'
    return dict(t=int(t),age=int(age),action=action,mark=float(mark),p_sell=float(result[-1]),
        best=best+1,stale=int(t-order['last']),reason='limit' if remaining==1 else 'oracle' if result[-1]>=.5 else 'utility',
        grid=np.rint(np.stack([ev,win,risk],1)*10000).astype(int).tolist())

if __name__=='__main__':
    d=read('july')
    target=entry_labels(d)
    print('Oracle entries',target[:,0].sum(),flush=True)
    net=train(d['X'],target,0)
    np.savez(ROOT/'entry.npz',**net)
    x,y,mask=exit_samples(d,index_quotes('july',d))
    print('Exit examples',len(y),flush=True)
    net=train(x,y,15,mask)
    np.savez(ROOT/'exit.npz',**net)
