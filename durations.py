"""Holding-time audit at fixed $0.75, plus shorter-limit replay without refitting."""
from study import *
def limit10(d,p,name):
    # At h<=10 an exit may be late by 3s. At the hard cap it must be written off.
    limited=dict(d)
    too_late=d['dt']>12
    limited['dt']=np.where(too_late,-1,d['dt'])
    limited['pnl']=np.where(too_late[:,:,None],-np.array(Q),d['pnl'])
    return portfolio(limited,p,0.,10)
def audit():
    s=json.loads((ROOT/'study.json').read_text())
    model=dict(np.load(ROOT/'multi.npz'))
    for split,name in [('validation','earlier'),('test',s['name'])]:
        d=read(name)
        p=outputs(model,d)
        s[split]['ten']=limit10(d,p,name)
        pnl=d['pnl'][d['fill'],:,1]
        s[split]['durations']=[dict(seconds=h,filled=len(pnl),positive=int((pnl[:,i]>0).sum()),
            missing=int((d['dt'][d['fill'],i]<0).sum()),mean=float(pnl[:,i].mean()))
            for i,h in enumerate(H)]
        print(split,s[split]['ten']['net'],s[split]['ten']['fills'])
    (ROOT/'study.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__': audit()
