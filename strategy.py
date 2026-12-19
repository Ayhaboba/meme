"""One signal per launch. Evaluate durations on the early interval only."""
from methods import fit, bandit
from collections import defaultdict, deque
from itertools import groupby
from operator import itemgetter
import csv
import gzip
import math

SOL = 57.75
FEE = .0125
FIXED = .00013
SIZE = 2.
START = 20.
LIMIT = .75
HOLDS = (1, 3, 5, 7, 10, 15, 30, 45, 60)


def load(path,creators):
    tapes = defaultdict(list)
    with gzip.open(path,'rt') as stream:
        rows = csv.reader(stream)
        header = next(rows)
        fields = itemgetter(*(header.index(k) for k in
            ('mint','ts','wallet','side','amount_sol','reserve_sol','price_sol')))
        for row in rows:
            mint,ts,wallet,side,vol,x,p = fields(row)
            tapes[mint].append((int(ts),wallet,side=='buy',float(vol),float(x),float(x)/float(p)))
    return sorted((tape[0][0],mint,creators.get(mint),tape) for mint,tape in tapes.items())


def independent(test,signals,chosen,hold,created):
    rows = []
    for launch in test:
        first,mint,_,tape = launch
        cohort = ('unknown' if mint not in created else
                  'new' if created[mint]>=1792097304 else 'older')
        record = dict(mint=mint,cohort=cohort,first_ts=first,swaps=len(tape),
                      signal=(first,mint) in chosen,hold=hold,net_usd='',exit_known='',
                      status='other_group' if (first,mint) in signals else 'no_signal')
        if (first,mint) in chosen:
            r = simulate([launch],hold,chosen)
            record['status'] = 'closed' if r['closed'] else 'unknown_exit' if r['unknown'] else 'no_entry'
            if r['entries']:
                record.update(net_usd=round(r['net'],7),exit_known=bool(r['closed']))
        # Unconditional reference: first observed trade as decision point, one second latency.
        entry = next((t for t in tape if first+1<=t[0]<=first+2),None)
        for h in HOLDS:
            key = f'reference_{h}s'
            record[key] = 'no_entry'
            if entry:
                end = entry[0]+h
                out = next((t for t in tape if t[0]==end),None)
                if out:
                    spend = (SIZE/SOL-FIXED)/(1+FEE)
                    qty = entry[-1]*spend/(entry[-2]+spend)*.9975
                    value = out[-2]*qty/(out[-1]+qty)*(1-FEE)*.9975
                    record[key] = round(max(0,(value-FIXED)*SOL)-SIZE,7)
                else:
                    record[key] = 'unknown_exit'
        # Counterfactual price from the most recent reserve state, excluding later swaps.
        if entry:
            for h in HOLDS:
                end = entry[0]+h
                key = f'last_state_{h}s'
                if end>1792108799:
                    record[key]='end_of_data'
                    continue
                last = next(t for t in reversed(tape) if t[0]<=end)
                spend = (SIZE/SOL-FIXED)/(1+FEE)
                qty = entry[-1]*spend/(entry[-2]+spend)*.9975
                value = last[-2]*qty/(last[-1]+qty)*(1-FEE)*.9975
                record[key] = round(max(0,(value-FIXED)*SOL)-SIZE,7)
        else:
            for h in HOLDS:
                record[f'last_state_{h}s']='no_entry'
        rows.append(record)
    assert len(rows)==len({r['mint'] for r in rows})==9794
    return rows


def simulate(launches, hold, signals_by_mint, delay=1, slip=.0025):
    cash = peak = START
    dd = 0.
    free_at = 0
    logs, marks = [], [[launches[0][0], START]]
    signals = missed = closed = wins = unknown = 0
    stopped = False
    for launch in launches:
        born, mint, _, tape = launch
        now = born + 15
        if (born,mint) not in signals_by_mint:
            continue
        signals += 1
        if now < free_at or stopped or cash < SIZE:
            missed += 1
            continue
        group,half,z,r2,zero = signals_by_mint[born,mint]
        logs.append([now, 'signal', mint, dict(h=hold,group=group,half=half,z=z,r2=r2)])
        due = now + delay
        entry = next((t for t in tape if due <= t[0] <= due + 1), None)
        if not entry:
            missed += 1
            free_at = due + 2
            logs.append([free_at, 'skipped', mint, {'reason':'late'}])
            continue
        ts, _, _, _, x, y = entry
        spend = (SIZE / SOL - FIXED) / (1 + FEE)
        qty = y * spend / (x + spend) * (1 - slip)
        logs.append([ts, 'buy', mint, {'usd': SIZE, 'h':hold}])
        # Holding time includes sell latency. The sell is scheduled at entry.
        end = ts + max(delay,min(hold,max(1,math.ceil(2*half))))
        reason='clock'
        for tick in tape:
            if tick[0]<ts:
                continue
            if tick[0]+delay>=end:
                break
            if tick[-2]/tick[-1]>=zero:
                end=tick[0]+delay
                reason='zero'
                break
        exit_tick = next((t for t in tape if t[0] == end), None)
        free_at = end + 1
        if exit_tick:
            x, y = exit_tick[-2:]
            proceeds = max(0., (x * qty / (y + qty) * (1 - FEE) * (1 - slip) - FIXED) * SOL)
            closed += 1
            wins += proceeds > SIZE
            kind = 'sell'
        else:
            unknown += 1
            proceeds = 0.
            kind = 'expired'
        cash += proceeds - SIZE
        logs.append([end, kind, mint, {'usd': proceeds, 'pnl': proceeds-SIZE, 'h':end-ts,'exit_rule':reason}])
        marks.append([end, cash])
        peak = max(peak, cash)
        dd = max(dd, 1-cash/peak)
        stopped = dd >= LIMIT or cash - SIZE < peak * (1-LIMIT)
    return dict(cash=cash, peak=peak, dd=dd, stop=stopped, net=cash-START,
                closed=closed,wins=wins,unknown=unknown,signals=signals,missed=missed,
                entries=closed+unknown,logs=logs[::-1],marks=marks)


def run(path):
    with gzip.open(path/'create.csv.gz','rt') as stream:
        events=list(csv.DictReader(stream))
    creators = {r['mint']:r['creator'] for r in events}
    created = {r['mint']:int(r['created']) for r in events}
    earlier = load(path/'earlier.csv.gz',creators)
    test = load(path/'pump.csv.gz',creators)
    split = test[0][0]
    cut = earlier[0][0]+(split-earlier[0][0])*2//3
    train = [r for r in earlier if r[0]+80<cut]
    validation = [r for r in earlier if r[0]>=cut]
    signals,share,n,report = fit(train+validation+test,cut,split)
    def reward(a,h):
        return simulate([a],h,signals)['net']
    counts,values = bandit(train,signals,HOLDS,reward)
    valid = [i for i,c in enumerate(counts) if c>=3]
    hold = HOLDS[max(valid or range(len(HOLDS)),key=values.__getitem__)]
    groups = []
    for group in range(4):
        subset = [a for a in validation if (a[0],a[1]) in signals and signals[a[0],a[1]][0]==group]
        results = [simulate([a],hold,signals) for a in subset]
        entries = sum(r['entries'] for r in results)
        net = sum(r['net'] for r in results)
        groups.append(dict(entries=entries,net=net,mean=net/max(1,entries)))
    candidates = [i for i,g in enumerate(groups) if g['entries']>=5]
    best = max(candidates or range(4),key=lambda i:groups[i]['mean'])
    chosen = {m:v for m,v in signals.items() if v[0]==best}
    approved = best in candidates and groups[best]['net']>0 and max(values)>0
    diagnostics = dict(factors=report,pca=share,fit=n,group=best,groups=groups,approved=approved,
                       bandit=list(zip(HOLDS,counts,values)),validation=len(validation))
    from spreads import portfolio
    diagnostics['book']=portfolio(test)
    from online import replay
    diagnostics['online']=replay(test,train,hold)
    audit = independent(test,signals,chosen,hold,created)
    diagnostics['coverage'] = {k:sum(r['status']==k for r in audit)
        for k in ('no_signal','other_group','no_entry','unknown_exit','closed')}
    diagnostics['individual_net'] = sum(r['net_usd'] or 0 for r in audit)
    diagnostics['overlap'] = len({a[1] for a in test}&{a[1] for a in earlier})
    ticks = defaultdict(lambda:[0,0.,0.])
    market = []
    count = 0
    for born,mint,creator,tape in test:
        for ts,wallet,buy,vol,x,y in tape:
            count += 1
            ticks[ts][0] += 1
            ticks[ts][1 if buy else 2] += vol
            if ts>=1792108199:
                market.append([ts,'trade',mint,dict(user=wallet,buy=buy,a=vol*1e9)])
    market = sorted(market,key=itemgetter(0),reverse=True)[:1500]
    states = {}
    for key, delay, slip in [('normal',1,.0025),('stress',2,.005)]:
        result = simulate(test,hold,chosen,delay,slip)
        logs = result.pop('logs')
        marks = result.pop('marks')
        finish = max(max(ticks),marks[-1][0])+1
        marks.append([finish-1,result['cash']])
        states[key] = dict(account=result, equity=result['cash'], start=split,t=finish,
            mode='quant',size=SIZE,delay=delay,slip=slip,hold=hold,usd=SOL,
            positions=[],pending=[],wallets={},address='',archive=True,
            ticks=sorted([t,*v] for t,v in ticks.items()),marks=marks,
            logs=dict(bot=logs,market=market,wallet=[],new=[]),
            counts=dict(tokens=len(test),market=count),training=len(train),
            diagnostics=diagnostics,
            copy_stats=dict(signals=result['signals'],filled=result['entries'],missed=result['missed']))
        result['sharpe']=sharpe(marks,split,finish)
        result['zero']=sum(r[1]=='sell' and r[3].get('exit_rule')=='zero' for r in logs)
    diagnostics['reference']=reference(test,hold,split,finish)
    return states,audit


def sharpe(marks,start,finish):
    from statistics import stdev,mean
    previous=balance=START
    returns=[]
    i=0
    for end in range(start+60,finish+60,60):
        while i<len(marks) and marks[i][0]<end:
            balance=marks[i][1]
            i+=1
        returns.append(balance/previous-1)
        previous=balance
    return mean(returns)/stdev(returns) if len(returns)>1 and stdev(returns)>0 else None


def reference(test,hold,start,finish):
    # Same trigger time, position size, and risk budget, without filtering.
    signals={(t,m):(0,60.,0.,0.,math.inf) for t,m,_,_ in test}
    r=simulate(test,hold,signals)
    return dict(net=r['net'],entries=r['entries'],sharpe=sharpe(r['marks'],start,finish))


def july(path):
    split=1783987200
    tape=load(path/'july.csv.gz',{})
    cut=tape[0][0]+(split-tape[0][0])*2//3
    train=[a for a in tape if a[0]+80<cut]
    valid=[a for a in tape if cut<=a[0] and a[0]+80<split]
    test=[a for a in tape if a[0]>=split]
    signals,share,n,report=fit(train+valid+test,cut,split)
    counts,values=bandit(train,signals,HOLDS,lambda a,h:simulate([a],h,signals)['net'])
    eligible=[i for i,c in enumerate(counts) if c>=3]
    hold=HOLDS[max(eligible or range(len(HOLDS)),key=values.__getitem__)]
    scores=[]
    for k in range(4):
        runs=[simulate([a],hold,signals) for a in valid
              if (a[0],a[1]) in signals and signals[a[0],a[1]][0]==k]
        count=sum(r['entries'] for r in runs)
        scores.append(sum(r['net'] for r in runs)/count if count>=5 else None)
    candidates=[i for i,v in enumerate(scores) if v is not None]
    best=max(candidates,key=scores.__getitem__) if candidates else 0
    chosen={m:v for m,v in signals.items() if v[0]==best}
    result=simulate(test,hold,chosen)
    return dict(train=len(train),validation=len(valid),test=len(test),hold=hold,group=best,
                scores=scores,net=result['net'],entries=result['entries'],unknown=result['unknown'],
                wins=result['wins'],closed=result['closed'],dd=result['dd'])
