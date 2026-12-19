"""Additional prior-only aggregators trained with the same masked loss."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .nn import fit_predict as fit_core


class Alternative(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        if mode=="deep_sets":
            self.encode=nn.Sequential(nn.Linear(6,24),nn.GELU(),nn.Linear(24,18))
            self.output=nn.Sequential(nn.Linear(37,20),nn.GELU(),nn.Linear(20,3))
        elif mode=="decay_rnn":
            self.incoming=nn.Linear(6,22)
            self.recurrent=nn.Linear(22,22,bias=False)
            self.rate=nn.Parameter(torch.full((22,),-1.6))
            self.output=nn.Linear(22,3)
        else:
            raise ValueError(mode)

    def forward(self,x):
        present=x[:,:,6:]>0
        if self.mode=="deep_sets":
            encoded=self.encode(x[:,:,:6])
            n=present.sum(dim=1).clamp(min=1)
            mean=(encoded*present).sum(dim=1)/n
            max_encoded=encoded.masked_fill(~present,-1e6).max(dim=1).values
            max_encoded=torch.where(present.any(dim=1),max_encoded,0)
            z=torch.cat((mean,max_encoded,torch.log1p(n)),dim=1)
        else:
            h=torch.zeros((x.shape[0],22),dtype=x.dtype,device=x.device)
            decay=torch.exp(-F.softplus(self.rate))
            for q in range(x.shape[1]):
                h=h*decay
                proposal=torch.tanh(self.incoming(x[:,q,:6])+self.recurrent(h))
                h=torch.where(present[:,q],proposal,h)
            z=h
        return self.output(z)


def fit_predict(name,tr,y,te,seed):
    return fit_core(name,tr,y,te,seed,constructor=Alternative),[]
