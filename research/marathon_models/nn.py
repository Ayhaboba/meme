"""CPU-capable jointly masked sequence learners; fit never consumes holdout labels."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class Temporal(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode=="torch_cnn":
            self.c1=nn.Conv1d(7,20,3,dilation=1)
            self.c2=nn.Conv1d(20,20,3,dilation=2)
            self.readout=nn.Linear(40,3)
        elif mode=="torch_gru":
            self.gru=nn.GRU(7,20,batch_first=True)
            self.readout=nn.Linear(20,3)
        elif mode=="torch_transformer":
            self.projection=nn.Linear(7,20)
            self.position=nn.Parameter(torch.zeros(16,20))
            self.encoder=nn.TransformerEncoderLayer(20,4,36,0.,batch_first=True,norm_first=True)
            self.readout=nn.Linear(20,3)
        else:
            raise ValueError(f"unknown architecture: {mode}")

    def forward(self, x):
        if self.mode=="torch_cnn":
            z=F.gelu(self.c1(F.pad(x.transpose(1,2),(2,0))))
            z=F.gelu(self.c2(F.pad(z,(4,0))))
            z=torch.cat((z[:,:,-1],z.mean(-1)),dim=-1)
        elif self.mode=="torch_gru":
            _, s=self.gru(x)
            z=s[0]
        else:
            z=self.projection(x)+self.position[:x.shape[1]]
            mask=torch.ones((x.shape[1],x.shape[1]),device=z.device,dtype=torch.bool).triu(1)
            z=self.encoder(z,src_mask=mask)[:,-1]
        return self.readout(z)


def fit_predict(name, train, targets, other, seed, *, constructor=Temporal):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    flat=train.reshape(-1,train.shape[-1])
    fit=flat[flat[:,6]>0]
    if len(fit)<30:
        raise ValueError("insufficient occupied training cells")
    m=fit.mean(0); m[6]=0
    s=np.maximum(fit.std(0),.001); s[6]=1
    def x_form(x):
        z=np.clip((x-m)/s,-10,10)
        z[:,:,:6]*=x[:,:,6,None]
        return torch.as_tensor(z,dtype=torch.float32)
    y_m=np.nanmean(targets,axis=0); y_m[1]=0
    y_s=np.maximum(np.nanstd(targets,axis=0),.001); y_s[1]=1
    xm, xe=x_form(train),x_form(other)
    observed=torch.as_tensor(np.isfinite(targets))
    y=torch.as_tensor(np.nan_to_num((targets-y_m)/y_s,nan=0),dtype=torch.float32)
    model=constructor(name)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
    model.train()
    for _ in range(10):
        ids=rng.permutation(len(train))
        for start in range(0,len(ids),256):
            ix=ids[start:start+256]
            out=model(xm[ix])
            wanted=y[ix]
            seen=observed[ix]
            loss_g=[]
            for j in range(3):
                use=seen[:,j]
                if torch.any(use):
                    f=F.binary_cross_entropy_with_logits if j==1 else F.mse_loss
                    loss_g.append(f(out[use,j],wanted[use,j]))
            if loss_g:
                opt.zero_grad(set_to_none=True)
                sum(loss_g).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
                opt.step()
    model.eval()
    with torch.inference_mode():
        fp=torch.cat([model(xe[i:i+512]) for i in range(0,len(xe),512)])
        fp[:,1]=fp[:,1].sigmoid()
    return fp.numpy()*y_s+y_m
