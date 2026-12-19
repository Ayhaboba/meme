"""Run with PYTHONPATH pointing at Ayhaboba/meme aeb4dd0. No orders, no network."""
from research.sequence_retrain import data as d
import sys,zipfile,math,collections as c,hashlib,json
import numpy as np
from bisect import bisect_left as bl,bisect_right as br
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
H=[1,3,5,7,10,15,30,60,120]
fees=.0125; slip=.0025; fx=57.75; net=.00013
def value(a,b,q=.75,fee=fees,s=slip,n=net):
    x,p=a[4:6]; z,u=b[4:6]
    v=(q/fx-n)/(1+fee)
    tok=x/p*v/(x+v)*(1-s)
    return max(0,(z*tok/(z/u+tok)*(1-fee)*(1-s)-n)*fx)/q-1
def fq(v):return [round(float(i),6) for i in np.quantile(v,[.05,.5,.95])]
def mean(v):return round(float(np.mean(v)),7) if len(v) else None
def obs(A,t,hi):
    times=[x[0] for x in A]; cut=br(times,t)
    w=A[bl(times,t-14):cut]; prev=[x for x in w if x[0]<t]
    f=[]
    for hist in [prev]:
        v=sum(x[3] for x in hist)
        f.extend([math.log1p(len(hist)),len(set(x[0] for x in hist)),math.log1p(v),
        math.log(hist[-1][4]) if hist else 0,t-hist[-1][0] if hist else 15])
        f.extend([sum(x[3]*x[2] for x in hist)/(v or 1),math.log(hist[-1][5]/hist[0][5]) if hist else 0,
        sum(x[2] for x in hist)/(len(hist) or 1),hist[-1][2] if hist else 0])
        b=[x[1] for x in hist if x[2] and x[1]]
        f.extend([len(set(b)),sum(i*i for i in c.Counter(b).values())/(len(b)**2 or 1),
          len(set(x[1] for x in hist if not x[2] and x[1])&set(b))])
    i=bl(times,t+2); r=dict(t=t,f=f,nextbuy=int(cut<len(A) and times[cut]<=t+3 and A[cut][2]),full=t+126<hi,
         depth=w[-1][4],history=len(prev),entry=int(i<len(A) and times[i]<=t+3))
    if not r['entry']:return r
    a=A[i]; u=times[i]; r.update(u=u)
    def quote(h):
        j=bl(times,u+h)
        if j<len(A) and times[j]<=u+h+3:return A[j]
    b=quote(5)
    r['known']=int(b is not None)
    if b:
        j=bl(times,b[0])
        r.update(y=value(a,b),win=int(value(a,b)>0),gross=b[5]/a[5]-1,imp=value(a,b,.75,0,0,0),
         fe=value(a,b,.75,fees,0,0),sl=value(a,b,.75,fees,slip,0),big=value(a,b,37.5),
         before=value(w[-1],b),move=a[5]/w[-1][5]-1,
         bestexec=max(value(aa,bb) for aa in A[i:br(times,u)] for bb in A[j:br(times,b[0])]),
         size=max(value(a,b,q)*q for q in [.5,.75,1.]),coststress=value(a,b)-.02,
         lots=[value(a,b,q) for q in [.5,.75,1,1.5,2,3,5,10,20,37.5]],selfcap=int(w[-1][4]*fx*.001>=37.5))
    if r['full']:
        r['h']={h:value(a,quote(h)) if quote(h) else None for h in H}
        r['exitknown']=any(quote(h) for h in range(1,16))
        r['holdknown']=any(x!=None for x in r['h'].values())
        r['exit']=max([value(a,quote(h)) for h in range(1,16) if quote(h)] or [-1])
        r['hold']=max([x for x in r['h'].values() if x is not None] or [-1])
        ahead=A[br(times,u):br(times,u+116)]
        seen=set(x[1] for x in A[:br(times,u)] if x[1] and x[2])
        vol=0; new=set(); hit={}
        for k,x in enumerate(ahead,1):
            if x[2]:
                vol+=x[3]
                if x[1] and x[1] not in seen:new.add(x[1])
            for name,ok in [('n5',k>=5),('n10',k>=10),('n20',k>=20),('new3',len(new)>=3),('in1',vol>=1)]:
                if ok:hit.setdefault(name,x[0]-u+1)
        r['event']={key:[h,value(a,quote(h)) if quote(h) else None] for key,h in hit.items()}
    return r
def stats(rows):
    e=[r for r in rows if r['entry']]; p=[r for r in e if r['known']]
    b=[r for r in e if r['full']]
    out=dict(counts=[len(rows),len(e),len(p)],empty=sum(not r['history'] for r in rows),depth=fq([r['depth'] for r in rows]), 
       means={k:mean([r[k] for r in p]) for k in ['gross','imp','fe','sl','y','big','win','move','before','bestexec','selfcap']},
       needed_unknown=-sum(r['y'] for r in p)/(len(e)-len(p)),above1=sum(r['y']>1 for r in p),
       clipped=mean([min(1,r['y']) for r in p]),median=float(np.median([r['y'] for r in p])),
       common=[len(b),sum(r['full'] for r in rows)],h={},event={})
    for k in H:
        vals=[r['h'][k] for r in b if r['h'][k]!=None]
        out['h'][k]=[len(vals),mean(vals),mean([x>0 for x in vals]),(sum(vals)+len(vals)-len(b))/len(b)]
    for k in ['n5','n10','n20','new3','in1']:
        hit=[r['event'][k] for r in b if k in r['event']]
        vals=[x for h,x in hit if x!=None]
        out['event'][k]=[len(hit),len(vals),mean(vals),(sum(vals)+len(vals)-len(b))/len(b)]
    both=[r for r in b if r['h'][5]!=None and r['h'][120]!=None]
    out['pair']=[len(both),mean([r['h'][5] for r in both]),mean([r['h'][120] for r in both]),mean([r['h'][5] for r in b if r['h'][5]!=None and r['h'][120]==None]),mean(sorted([r['h'][120] for r in both])[:-5])]
    out['depth_cap_375']=sum(r['depth']*fx*.001>=37.5 for r in rows)
    out['lots']={str(q):[mean([r['lots'][j] for r in p]),sum(r['depth']*fx*.001>=q for r in rows)] for j,q in enumerate([.5,.75,1,1.5,2,3,5,10,20,37.5])}
    out['shallow']=sum(r['depth']<30 for r in rows)
    out['who']={}
    for i in [0,1,2]:
        group=[r for r in rows if (0 if r['depth']<20 else 1 if r['depth']<30 else 2)==i]
        out['who'][i]=[len(group),sum(r.get('known',0) for r in group),mean([r['y'] for r in group if r.get('known')])]
    return out
def bounds(rows):
    # Greedy ex-ante 130 s spacing. Uniform hash choice among tied signals.
    blocks={}; start=-1000
    for r in sorted(rows,key=lambda x:x['t']):
        if r['full']:
            if r['t']>=start+130:start=r['t']
            g=blocks.setdefault(start,[])
            if not g or g[0]['t']==r['t']:g.append(r)
    def pnl(r,k='y'):
        if not r['entry']:return 0.
        if k in ('exit','hold'):return .75*r[k]
        if not r['known']:return -.5 if k=='size' else -.75
        if k=='size':return r[k]
        if k=='enter':return max(0,.75*r['y'])
        return .75*r[k]
    # Enter oracle can skip unpriced positions.
    def score(r,k):
        return max(0,pnl(r)) if k=='enter' else pnl(r,k)
    def run(seed):
        chosen=[min(g,key=lambda r:hashlib.sha256((str(seed)+'|'+r['key']).encode()).digest()) for g in blocks.values()]
        stop=next((i+1 for i,r in enumerate(chosen) if r.get('known')==0),len(chosen))
        # Same single-position strict ledger. Unknown means persistent lock, no reset.
        strict={}
        for k in ('y','enter','exit','hold','size','bestexec','token'):
            value_sum=0.; count=0; lock=0.
            for g,r in zip(blocks.values(),chosen):
                if k=='token': r=max(g,key=pnl)
                if k=='enter' and pnl(r)<=0:continue
                if not r['entry']:continue
                count+=1
                value_sum+=score(r,'y' if k=='token' else k)
                if (not r[k+'known'] if k in ('hold','exit') else not r['known']):
                    lock=.5 if k=='size' else .75
                    break
            strict[k]=[value_sum,count,lock]
        return dict(strict=strict,strict_free=sum(score(r,'y') for r in chosen[:stop]))|{k:sum(score(r,k) for r in chosen) for k in ('y','enter','exit','hold','size','bestexec','gross')}|dict(
        token=sum(max(pnl(r) for r in g) for g in blocks.values()),unknown=sum(r.get('known')==0 for r in chosen),
        known=sum(r.get('known',0) for r in chosen),strict_stop=next((i+1 for i,r in enumerate(chosen) if r.get('known')==0),None))
    runs=[run(i) for i in range(128)]
    return dict(blocks=len(blocks),multi=sum(len(g)>1 for g in blocks.values()),seed0=runs[0],uniform_mean={k:mean([r[k] for r in runs]) for k in runs[0] if k not in ('strict_stop','strict')},strict_mean={k:np.mean([r['strict'][k] for r in runs],axis=0).tolist() for k in runs[0]['strict']},uniform_range=fq([r['y'] for r in runs]))
def info(train,test):
    out={}
    for k in ('nextbuy','entry','known','win'):
        tr=[r for r in train if k in r];te=[r for r in test if k in r]
        y=np.array([r[k] for r in te]); z=np.array([r[k] for r in tr]);scores=[]; details=[]
        for m in [0,5,9,12]:
            if not m:p=np.full(len(y),z.mean())
            else:
                model=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=500))
                model.fit([r['f'][:m] for r in tr],z)
                p=model.predict_proba([r['f'][:m] for r in te])[:,1]
            loss=-np.log2(np.clip(np.where(y,p,1-p),1e-12,1))
            scores.append(loss);details.append([mean(loss),mean((y-p)**2)])
        diff=scores[1]-scores[-1]
        ids=np.array([r['t']//600 for r in te]);idx=np.unique(ids)
        groups=np.array([[diff[ids==i].sum(),(ids==i).sum()] for i in idx])
        rng=np.random.default_rng(746); sims=groups[rng.integers(len(idx),size=(2000,len(idx)))].sum(1)
        out[k]=dict(n=[len(tr),len(te)],rates=[mean(z),mean(y)],scores=details,delta=mean(diff),blocks=len(idx),
                    within_day_95=np.quantile(sims[:,0]/sims[:,1],[.025,.975]).tolist())
    return out
if __name__=='__main__':
    assert d.sha(sys.argv[1])==d.PIN
    O={};seen=set();R=[];masked=[]
    with zipfile.ZipFile(sys.argv[1]) as z:
        for name in ['july','earlier','pump']:
            _,T,C=d.read_member(z,name); lo=min(a[0][0] for a in T.values());hi=max(a[-1][0] for a in T.values())+1
            L=[];M=[];matched=[];changed=lost=cont=0; span=[]; freq=c.Counter(x[1] for a in T.values() for x in a if x[1])
            suspect="BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s" 
            for mint,A in T.items():
                if mint in seen:continue
                sig=d.first_signal(A,lo,hi)
                if not sig:continue
                r=obs(A,sig[0],hi);r['key']=mint
                ref=d.outcome(A,sig[0])
                assert r.get('known')==ref['exit_available'] and r['entry']==ref['entry_available']
                if r.get('known'):assert abs(r['y']-ref['net_return'])<1e-10
                span.append(A[-1][0]-A[0][0])
                if any(x[1]==suspect for x in A):
                    alt=d.first_signal([(x[0],'' if x[1]==suspect else x[1],*x[2:]) for x in A],lo,hi)
                    if alt is not None:
                        clean=[(x[0],'' if x[1]==suspect else x[1],*x[2:]) for x in A]
                        altrow=obs(clean,alt[0],hi)
                        altrow['key']=mint
                        M.append(altrow)
                        if alt[0]!=sig[0] and r.get('known') and altrow.get('known'):
                            matched.append([alt[0]-sig[0],r['y'],altrow['y']])
                    if alt is None:lost+=1
                    elif alt[0]!=sig[0]:changed+=1
                    cont+=1
                else:M.append(r)
                L.append(r)
            seen.update(T);del T
            R.append(L);O[name]=stats(L);O[name]['oracle']=bounds(L)
            masked.append(M)
            O[name]['masked']=dict(n=len(M),entries=sum(r['entry'] for r in M),priced=sum(r.get('known',0) for r in M),net=mean([r['y'] for r in M if r.get('known')]),paired_n=len(matched),paired_lag_old_new=np.mean(matched,axis=0).tolist() if matched else None,oracle=bounds(M))
            O[name]['identity']=[freq[suspect],C['valid'],cont,changed,lost,max(span),fq(span)]
            print(name,O[name]['counts'],file=sys.stderr,flush=True)
    for i,j in [(0,1),(0,2),(1,2)]:O[str(i)+str(j)]=info(R[i],R[j])
    O['masked12']=info(masked[1],masked[2])
    print(json.dumps(O,indent=2,allow_nan=False))
