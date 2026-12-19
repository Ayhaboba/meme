"""Atomic, process-local settings. No remote execution or trading credentials."""
from threading import Lock
from math import isfinite
lock=Lock()
limits=dict(profile=(20,100),threshold=(0,100),fill=(0,100),percent=(2.5,5),losses=(1,12),dd=(3,50),delay=(1,6),hold=(0,60))
state=dict(profile=20,threshold=10,fill=50,percent=5,losses=3,dd=10,delay=2,hold=60,paused=False)
def configure(changes):
    if not isinstance(changes,dict):raise ValueError()
    for key,v in changes.items():
        if key=='paused' and type(v)==bool:continue
        if key not in limits or type(v) not in (int,float) or not isfinite(v):raise ValueError()
        lo,hi=limits[key]
        if not lo<=v<=hi or (key in ('profile','losses','hold','delay') and type(v)!=int):raise ValueError()
        if key=='profile' and v not in (20,100):raise ValueError()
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
