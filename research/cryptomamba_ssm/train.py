"""Fit the compact CryptoMamba-SSM adaptation on pinned market-print history (not receipt clocks)."""
from argparse import ArgumentParser
from bisect import bisect_right
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import HORIZONS, N_FEATURES, REGIMES, SCHEMA, SHAPES, WIDTH, WINDOW, decode_bar, infer, window
from research.sequence_retrain import data

SEED, EPOCHS, BATCH = 872123, 8, 256
PIN = '3732459dda85e3ecc78f69894043f1779290b1a64b93148f0fb588eb3668d1c9'
FLOOR = .0005
MAX_PER_MINT = 2


class Net(nn.Module):
    def __init__(self, mean, std, offsets):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        self.p = nn.ParameterDict()
        for k, shape in SHAPES.items():
            if k in ('mean','std'):
                continue
            v = torch.zeros(shape)
            if k.endswith('_w') or k == 'regime_rate':
                v.normal_(0,.18)
            if k == 'output_b':
                v[:len(HORIZONS)] = torch.as_tensor(offsets,dtype=v.dtype)
            if k == 'base_rate':
                v[:] = -1.
            self.p[k] = nn.Parameter(v)

    def forward(self, x):
        w = self.p
        x = ((x-self.mean)/self.std).clamp(-10,10)
        seq = F.pad(x.cumsum(dim=1),(0,0,1,0))
        stamps = torch.arange(1,WINDOW+1,device=x.device)
        branches = torch.stack([torch.tanh(((seq[:,stamps]-seq[:,(stamps-s).clamp(min=0)]) /
                                    stamps.clamp(max=s)[:,None]) @ w['scale_w'][i] + w['scale_b'][i])
                                    for i,s in enumerate((1,4,16))],dim=2)
        weights = (x @ w['fusion_w'] + w['fusion_b']).softmax(-1)
        z = (branches*weights.unsqueeze(-1)).sum(dim=2)
        ctx = torch.cat((z,x[:,:,[4,1,3]]),dim=-1)
        pos,neg,c,delta = (ctx @ w['select_w']+w['select_b']).chunk(4,dim=-1)
        regime = (z @ w['regime_w']+w['regime_b']).softmax(-1)
        rates = F.softplus(w['base_rate']+regime @ w['regime_rate'])+.01
        drive = (z @ w['input_w']+w['input_b']+x[:,:,[0]]*w['signed_w']).tanh()
        decay = (-rates*F.softplus(delta)).exp()
        source = (1-decay)*(pos.sigmoid()*drive.clamp(min=0)+neg.sigmoid()*drive.clamp(max=0))
        state = torch.zeros_like(drive[:,0])
        trail=[]
        for i in range(WINDOW):
            state = decay[:,i]*state + source[:,i]
            if i>=WINDOW-8:
                trail.append(state)
        h = c[:,-8:].sigmoid()*torch.stack(trail,dim=1) + .15*drive[:,-8:]
        a = torch.cat((h,x[:,-8:,[4]]),dim=-1)
        score = ((a[:,-1:]@w['q_w']) * (a@w['k_w'])).sum(-1)/math.sqrt(WIDTH)
        score = score + F.softplus(w['similarity'])*(-.5*(a[:,-1:,-1]-a[:,:,-1]).square()).exp()
        context = (score.softmax(-1).unsqueeze(-1)*(h@w['v_w'])).sum(1)
        enhanced = h[:,-1] + w['gate'].sigmoid()*(torch.cat((h[:,-1],context),dim=-1)@w['context_w']).tanh()
        mu,logvar = (enhanced @ w['output_w']+w['output_b']).chunk(2,dim=-1)
        return mu,logvar.clamp(-5,3)

    def numeric(self):
        return dict(mean=self.mean.detach().numpy(),std=self.std.detach().numpy(),
                    **{k:v.detach().numpy() for k,v in self.p.items()})


def labels(t, candles, stamps):
    index = bisect_right(stamps,t)
    if not index:
        return np.full(len(HORIZONS),np.nan,dtype=np.float32)
    previous = decode_bar(candles[index-1])[1]
    result = []
    for h in HORIZONS:
        rows = candles[index:bisect_right(stamps,t+h)]
        if len(rows)<2:
            result.append(np.nan)
        else:
            points = [previous,*[decode_bar(row)[1] for row in rows]]
            result.append(np.sqrt(np.sum(np.diff(points)**2)))
    return np.asarray(result,dtype=np.float32)


def bars(tape, stress=False):
    """Min, max and sum do not depend on unproven intra-second trade order."""
    out = {}
    for i, row in enumerate(tape):
        t = row[0] + (i%3 if stress else 0)
        price, amount = row[5]*1e9,row[3]
        if t in out:
            b = out[t]
            b[3],b[4],b[5] = max(b[3],price),min(b[4],price),b[5]+amount
        else:
            out[t]=[t,price,price,price,price,amount]
    return [out[t] for t in sorted(out)]


def examples(tapes, label_end, excluded=(), stress_data=None):
    arrays, targets, stress, stress_ids = [],[],[],[]
    attempted, quote_windows, admitted_mints = 0,0,0
    for mint, tape in sorted(tapes.items()):
        if mint in excluded:
            continue
        if len(tape)<9:
            continue
        candles = bars(tape)
        stamps = tuple(x[0] for x in candles)
        last_t = stamps[0]-10
        kept=0
        for t in stamps:
            if t < last_t+10 or t + max(HORIZONS) > label_end:
                continue
            # Only observed decisions and strictly prior inputs. Select first
            # eligible prefix independent of the volatility it will experience.
            attempted += 1
            X,_,_,_ = window(t,candles[max(0,bisect_right(stamps,t-WINDOW)):bisect_right(stamps,t)])
            if X is None:
                continue
            quote_windows += 1
            last_t = t
            kept += 1
            Y = labels(t,candles,stamps)
            if not np.all(np.isnan(Y)):
                if stress_data:
                    perturbed = bars(tape,stress=True)
                    Xs,_,_,_ = window(t,perturbed[:bisect_right(tuple(c[0] for c in perturbed),t)])
                    if Xs is not None:
                        stress_ids.append(len(arrays))
                        stress.append(Xs)
                arrays.append(X)
                targets.append(Y)
            if kept >= MAX_PER_MINT:
                break
        admitted_mints += int(kept>0)
    return (np.asarray(arrays,dtype=np.float32),np.asarray(targets,dtype=np.float32),
            (np.asarray(stress,dtype=np.float32),np.asarray(stress_ids,dtype=int)),
            dict(attempted=attempted,observable_prefixes=quote_windows,distinct_mints=admitted_mints,labeled=len(arrays)))


def json_write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)+'\n',encoding='utf8')


def metrics(pred, logvar, X, Y, median):
    out={}
    for i,h in enumerate(HORIZONS):
        use=np.isfinite(Y[:,i])
        y=Y[use,i]*100
        p=np.maximum(0,(np.exp(np.clip(pred[use,i], np.log(FLOOR),np.log(10.)))-FLOOR)*100)
        e=X[use,-1,5]*math.sqrt(h)*100
        persist=np.sqrt(np.sum(X[use,-h:,0]**2,axis=1))*100
        lo,hi=np.exp(np.clip(pred[use,i,None]+np.array([[-1.28,1.28]])*np.exp(.5*logvar[use,i,None]),np.log(FLOOR),np.log(10.))).T
        out[str(h)]=dict(n=int(len(y)),mamba_mae=float(np.mean(abs(p-y))),ewma_mae=float(np.mean(abs(e-y))),
                        persistence_mae=float(np.mean(abs(persist-y))),train_median_mae=float(np.mean(abs(median[i]*100-y))),
                        mamba_mean=float(np.mean(p)),target_mean=float(np.mean(y)),
                        nominal_80pct_log_interval_coverage=float(np.mean((lo-FLOOR <= y/100)&(y/100<=hi-FLOOR))))
    return out


def evaluate(model, X, Y, median):
    outputs = [model(torch.as_tensor(X[i:i+1024])) for i in range(0,len(X),1024)]
    mu,lv = [torch.cat(a).numpy() for a in zip(*outputs)]
    for i in np.linspace(0,len(X)-1,32,dtype=int):
        a,b = infer(X[i],model.numeric())
        np.testing.assert_allclose(mu[i],a,rtol=2e-6,atol=2e-6)
        np.testing.assert_allclose(lv[i],b,rtol=2e-6,atol=2e-6)
    return metrics(mu,lv,X,Y,median)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    a=parser.parse_args()
    if data.sha(a.archive)!=PIN:
        raise ValueError('archive hash mismatch')
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with ZipFile(a.archive) as z:
        cohorts=[data.read_member(z,name) for name in ('july','earlier','pump')]
    bounds=[(min(t[0][0] for t in tapes.values()), max(t[-1][0] for t in tapes.values())) for _,tapes,_ in cohorts]
    if not bounds[0][1] < bounds[1][0] <= bounds[1][1] < bounds[2][0]:
        raise ValueError('overlapping chronological files')
    Xs,Ys,stats=[],[],[]
    unseen=set(cohorts[2][1])
    for i,(name,tapes,counts) in enumerate(cohorts):
        X,Y,xy,s=examples(tapes,bounds[i][1],unseen if i<2 else (),stress_data=i==2)
        (Xs if i<2 else []).append(X)
        (Ys if i<2 else []).append(Y)
        stats.append(dict(file=name,raw=dict(counts),utc=[datetime.fromtimestamp(v,timezone.utc).isoformat() for v in bounds[i]],
                          excluded_mints=len(set(tapes)&unseen) if i<2 else 0,**s))
        print(stats[-1],flush=True)
    Xt,Yt=np.concatenate(Xs),np.concatenate(Ys)
    Xtest,Ytest,Xstress,stress_ids=X,Y,*xy
    train_median=np.nanmedian(Yt,axis=0)
    logs=np.log(Yt+FLOOR)
    net=Net(Xt.mean(axis=(0,1)),np.maximum(Xt.std(axis=(0,1)),.001),np.nanmean(logs,axis=0))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0001)
    Xt=torch.as_tensor(Xt)
    valid=torch.as_tensor(np.isfinite(logs))
    Yt=torch.as_tensor(np.nan_to_num(logs,nan=0.))
    for epoch in range(EPOCHS):
        scores=[]
        for batch in torch.randperm(len(Yt)).split(BATCH):
            mu,lv=net(Xt[batch])
            nll=(.5*(lv+(Yt[batch]-mu).square()*(-lv).exp()))[valid[batch]].mean()
            optimizer.zero_grad(); nll.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            scores.append(float(nll.detach()))
        print('epoch',epoch+1,round(float(np.mean(scores)),6),flush=True)
    net.eval()
    with torch.inference_mode():
        baseline=evaluate(net,Xtest,Ytest,train_median)
        stress=evaluate(net,Xstress,Ytest[stress_ids],train_median)
        stress_control=evaluate(net,Xtest[stress_ids],Ytest[stress_ids],train_median)
    a.out.mkdir(parents=True,exist_ok=False)
    json_write(a.out/'weights.json',dict(schema=SCHEMA,archive_sha256=PIN,seed=SEED,epochs=EPOCHS,
                                         weights={k:v.tolist() for k,v in net.numeric().items()}))
    weights_sha=sha256((a.out/'weights.json').read_bytes()).hexdigest()
    stats=dict(weights_sha256=weights_sha,torch=str(torch.__version__),numpy=np.__version__,parameters=sum(p.numel() for p in net.parameters()),
               cohort_stats=stats,heldout_oct_development=baseline,
               deterministic_arrival_jitter_0_1_2s=stress,same_jitter_subset_no_jitter=stress_control,n_train=int(len(Yt)),
               seed=SEED,epochs=EPOCHS)
    json_write(a.out/'result.json',stats)
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
