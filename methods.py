"""Small CPU implementations of five methods, using only the Python standard library."""
from math import cos, exp, log, pi, sqrt
from random import Random
from statistics import fmean


def dot(a,b):
    return sum(x*y for x,y in zip(a,b))


def regression(x,y):
    mx,my = fmean(x),fmean(y)
    dx = [v-mx for v in x]
    slope = dot(dx,[v-my for v in y]) / max(dot(dx,dx),1e-15)
    residual = [b-my-slope*a for a,b in zip(dx,y)]
    return slope,residual


def trajectory(launch):
    born, mint, creator, tape = launch
    if tape[0][0] != born:
        return None
    first = tape[0][-2]/tape[0][-1]
    buyers = set()
    path = []
    flow = volume = n = 0
    last = -10
    for age in range(15):
        while n<len(tape) and tape[n][0]<=born+age:
            ts,w,buy,amount,x,y = tape[n]
            if not buy and w==creator:
                return None
            if buy and w and w!=creator:
                buyers.add(w)
            flow += amount if buy else -amount
            volume += amount
            last = age
            n += 1
        path.append(log((x/y)/first))
    if last < 12 or len(buyers)<3 or not volume:
        return None
    return path,[log(n),log(len(buyers)),flow/volume,log(1+volume),path[-1]]


def features(row,benchmark):
    path,values = row
    slope,spread = regression(benchmark,path)
    variance = dot(spread,spread)/len(path)
    total = sum((x-fmean(path))**2 for x in path)
    r2 = 1-dot(spread,spread)/max(total,1e-15)
    rho,_ = regression(spread[:-1],spread[1:])
    half = -log(2)/log(rho) if 0<rho<1 else None
    z = spread[-1]/sqrt(max(variance,1e-15))
    return values+[slope,r2,z],half


def fit(launches,cut,split):
    from factors import transform
    samples = [(a,row) for a in launches if (row:=trajectory(a))]
    n = sum(a[0]+80<cut for a,row in samples)
    if n<12:
        raise ValueError('Мало активных запусков для PCA')
    benchmark = list(map(fmean,zip(*(r[0] for _,r in samples[:n]))))
    stats = [features(r,benchmark) for _,r in samples]
    def target(a):
        # Five-second mark return. Zero encodes lack of a usable quote for supervised axes.
        t=a[0]+16
        prices={tick[0]:tick[-2]/tick[-1] for tick in a[-1] if t<=tick[0]<=t+5}
        if t not in prices or t+5 not in prices:
            return 0.
        return log(prices[t+5]/prices[t])
    outcomes=[target(a) for a,row in samples if a[0]<split]
    labels,share,report=transform([v for v,h in stats],n,outcomes[:n],outcomes[n:])
    signals = {}
    for (a,row),(v,h),label in zip(samples,stats,labels):
        if h and h<=60 and v[-1]<-1:
            path=row[0]
            slope,spread=regression(benchmark,path)
            equilibrium=path[-1]-spread[-1]
            first=a[-1][0]
            signals[(a[0],a[1])] = (label,h,v[-1],v[-2],exp(equilibrium)*first[-2]/first[-1])
    return signals,share,n,report


def bandit(train,signals,holds,reward):
    # Choose one action before observing the payout. Skip overlapping episodes.
    rng = Random(123)
    counts = [0]*len(holds)
    values = [0.]*len(holds)
    busy = -1
    for a in train:
        if (a[0],a[1]) not in signals or a[0]<busy:
            continue
        if 0 in counts:
            arm = counts.index(0)
        elif rng.random()<.2:
            arm = rng.randrange(len(holds))
        else:
            arm = max(range(len(holds)),key=values.__getitem__)
        outcome = reward(a,holds[arm])
        busy = a[0]+holds[arm]+4
        counts[arm] += 1
        values[arm] += (outcome-values[arm])/counts[arm]
    return counts,values
