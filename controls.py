"""Atomic, process-local settings. No remote execution or trading credentials."""
from threading import Lock
from math import isfinite
lock=Lock()
limits=dict(profile=(20,100),threshold=(0,100),fill=(0,100),percent=(0.1,100),losses=(1,100),dd=(0.1,100),delay=(1,60),hold=(0,600))
state=dict(profile=20,threshold=10,fill=50,percent=5,losses=3,dd=10,delay=2,hold=60,paused=False)
def validate(changes):
    if not isinstance(changes,dict):raise ValueError()
    for key,v in changes.items():
        if key=='paused' and type(v)==bool:continue
        if key not in limits or type(v) not in (int,float) or not isfinite(v):raise ValueError()
        lo,hi=limits[key]
        if not lo<=v<=hi or (key in ('profile','losses','hold','delay') and type(v)!=int):raise ValueError()
        if key=='profile' and v not in (20,100):raise ValueError()

def paper_capital(v):
    if type(v) not in (int,float) or not isfinite(v) or not 1<=v<=10000 or round(v,2)!=v:
        raise ValueError('Виртуальный старт: от $1 до $10 000, до двух знаков после запятой.')
    return float(v)

def configure(changes):
    validate(changes)
    with lock:
        state.update(changes)
        return state.copy()
def apply(a,c):
    a.threshold=c['threshold']/100
    a.min_fill=c['fill']/100
    a.percent=c['percent']
    a.stop_after=c['losses']
    a.drawdown=c['dd']
    a.paused=c['paused']
    a.delay=c['delay']
    a.limit=c['hold'] or None
