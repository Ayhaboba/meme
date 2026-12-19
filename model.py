"""Multi-task MLP shared by walk-forward evaluation and demo."""
import numpy as np
from oracle import ROOT,H,Q,FEATURES
K=len(H)*len(Q)
def labels(d):
    pnl=d['pnl']
    r=pnl/np.float32(Q)
    hit=pnl.max((1,2))>0
    best=pnl.reshape(len(r),-1).argmax(1)
    target=np.column_stack([np.minimum(r,1).reshape(-1,K),(r>0).reshape(-1,K),
        ((d['mae']<=-.1)&d['fill'][:,None,None]).reshape(-1,K),
        hit,d['fill'],np.eye(len(H))[best//len(Q)]*hit[:,None],np.eye(len(Q))[best%len(Q)]*hit[:,None]])
    return target.astype('f')

def predict(model,X):
    h=np.clip((X-model['mean'])/model['std'],-5,5)
    for i in range(4):
        h=h@model[f'w{i}']+model[f'b{i}']
        if i<3: h=np.tanh(h)
    h[:,K:]=1/(1+np.exp(-np.clip(h[:,K:],-30,30)))
    return h

def decide(pred,X,cap=1.,max_hold=15):
    # Rank by expected dollars with downside penalty. The score is not a probability.
    q=np.tile(np.float32(Q),len(H))
    ev=pred[:,:K]
    risk=pred[:,K*2:K*3]
    permitted=q<=np.minimum(cap,np.exp(X[:,-4])*57.75*.001)[:,None]
    permitted[:,max_hold*len(Q):]=False
    score=np.where(permitted,(ev-.05*risk)*q,-np.inf)
    a=score.argmax(1)
    return a,score[np.arange(len(a)),a]

def fit(X,Y):
    rng=np.random.default_rng(42)
    model=dict(mean=X.mean(0,dtype='d').astype('f'),std=X.std(0,dtype='d').astype('f')+1e-6)
    X=np.clip((X-model['mean'])/model['std'],-5,5)
    for i,(a,b) in enumerate([(len(FEATURES),64),(64,32),(32,16),(16,Y.shape[1])]):
        model[f'w{i}']=rng.normal(0,1/np.sqrt(a),(a,b)).astype('f')
        model[f'b{i}']=np.zeros(b,'f')
    moment,variance={},{}
    step=0
    for epoch in range(8):
        for ids in np.array_split(rng.permutation(len(X)),max(1,len(X)//512)):
            step+=1
            layers=[X[ids]]
            for i in range(4):
                z=layers[-1]@model[f'w{i}']+model[f'b{i}']
                layers.append(np.tanh(z) if i<3 else z)
            z[:,K:]=1/(1+np.exp(-np.clip(z[:,K:],-30,30)))
            grad=(z-Y[ids])/len(ids)
            grad[:,:K]*=4
            for i in reversed(range(4)):
                w=f'w{i}'
                prev=grad@model[w].T*(1-layers[i]**2) if i else None
                for key,g in [(w,layers[i].T@grad),(f'b{i}',grad.sum(0))]:
                    moment[key]=.9*moment.get(key,0)+.1*g
                    variance[key]=.999*variance.get(key,0)+.001*g*g
                    model[key]-=.001*moment[key]/(1-.9**step)/(np.sqrt(variance[key]/(1-.999**step))+1e-8)
                grad=prev
        print('epoch',epoch+1,flush=True)
    return model

def read(name):
    with np.load(ROOT/f'{name}.cache.npz') as data:
        return dict(data)

if __name__=='__main__':
    d=read('july')
    model=fit(d['X'],labels(d))
    np.savez(ROOT/'multi.npz',**model)
