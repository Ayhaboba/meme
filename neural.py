"""Shared feature, execution and risk rules for paper trading."""
from collections import defaultdict,deque
from math import log,sqrt,floor
from pathlib import Path
import numpy as np
from strategy import SOL,FEE,FIXED,START

ROOT=Path(__file__).resolve().parent
MIN=.50
EDGE=.01

def buy(size,x,y):
    s=(size/SOL-FIXED)/(1+FEE)
    return y*s/(x+s)*.9975

def sell(q,x,y):
    return max(0,(x*q/(y+q)*(1-FEE)*.9975-FIXED)*SOL)

def observe(window,t,rows):
    window.extend(rows)
    while window and window[0][0]<t-14:
        window.popleft()
    if len(window)<8 or window[0][0]>t-10:
        return
    x,y=window[-1][-2:]
    prices=[log(a/b) for *_,a,b in window]
    dif=[b-a for a,b in zip(prices,prices[1:])]
    volume=sum(r[3] for r in window)
    flow=sum(r[3] if r[2] else -r[3] for r in window)
    return [log(x),log(len(window)),log(len(rows)),log(1+volume),flow/max(volume,1e-10),
            len({r[1] for r in window})/len(window),prices[-1]-prices[0],
            prices[-1]-max(prices),dif[-1],sqrt(sum(v*v for v in dif)/len(dif)),
            len({r[0] for r in window})/15, float(rows[-1][2])]

def predict(model,X):
    h=np.clip((np.asarray(X)-model['mean'])/model['std'],-5,5)
    for i in range(4):
        h=h@model[f'w{i}']+model[f'b{i}']
        if i<3:
            h=np.tanh(h)
    return h[:,0]

def size_for(cash,peak,score,vol,x):
    if not score>EDGE:
        return 0.
    cap=min(cash*.05,cash-.90*peak,x*SOL*.001)
    amount=cap*min(1,.5+(score-EDGE)*10)/(1+vol*8)
    return floor(amount*100)/100 if amount>=MIN else 0.

class Neural:
    def __init__(self,model=None):
        self.model=model if model is not None else dict(np.load(ROOT/'weights.npz'))
        self.enabled=bool(self.model['enabled'])
        self.cash=self.peak=START
        self.drawdown=0.
        self.pending=None
        self.orders=[]
        self.windows=defaultdict(deque)
        self.losses=self.evaluated=0
        self.note='Сбор данных'
        self.score=None

    @property
    def stopped(self):
        return self.losses>=3 or min(self.cash*.05,self.cash-.90*self.peak)<MIN

    def finish(self,t,value,reason):
        p=self.pending
        pnl=value-p['size']
        self.cash+=pnl
        self.peak=max(self.peak,self.cash)
        self.drawdown=max(self.drawdown,1-self.cash/self.peak)
        self.losses=self.losses+1 if pnl<0 else 0
        self.orders.append([t,p['mint'],p['size'],pnl,self.cash,p['score'],reason])
        self.pending=None
        self.note='Нет цены выхода · списано' if reason=='unknown' else 'Выход'

    def step(self,t,events):
        p=self.pending
        if p and t>=p['due']:
            rows=events.get(p['mint'])
            if 'qty' in p:
                if rows and t<=p['due']+3:
                    self.finish(t,sell(p['qty'],*rows[0][-2:]),'clock')
                elif t>=p['due']+3:
                    self.finish(t,0.,'unknown')
            elif not rows or t!=p['due'] or rows[0][-2]*SOL*.001<p['size']:
                self.pending=None
                self.note='Вход отменён'
            else:
                p.update(qty=buy(p['size'],*rows[0][-2:]),due=t+1)
                self.note='Позиция открыта'
        candidates=[]
        for m,rows in events.items():
            f=observe(self.windows[m],t,rows)
            if f and not self.pending and not self.stopped:
                candidates.append((m,f,rows[-1][-2]))
        if not candidates:
            return
        scores=predict(self.model,[c[1] for c in candidates])
        self.evaluated+=len(scores)
        self.score=float(max(scores))
        self.note='Проверка модели не пройдена' if not self.enabled else 'Пропуск по прогнозу или риску'
        if not self.enabled:
            return
        for i in np.argsort(-scores):
            m,f,x=candidates[i]
            score=float(scores[i])
            size=size_for(self.cash,self.peak,score,f[9],x)
            if size:
                self.pending=dict(mint=m,size=size,due=t+2,duration=1,score=score)
                self.note='Заявка'
                break
