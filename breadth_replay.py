"""One preregistered BR-01 virtual replay. No wallet, RPC, or transaction creation."""
import argparse
import bisect
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

import numpy as np
from breadth_archive import ordered_visible, raw_aug, october_qa

USD_PER_SOL=57.75
UNIT=1_000_000_000
FX=USD_PER_SOL/UNIT
STAKE=.75; INITIAL=20.; BUDGET=int(STAKE/FX)
SCENARIOS={'base':(1,1,25,130000),'adverse':(3,2,50,260000)}


@dataclass(frozen=True)
class Bar:
    mint:str; n:int; nb:int; u:int; depth:float
    def stratum(self):
        return (bisect.bisect_right((8,16),self.n),
                0 if self.nb*3<self.n*2 else 1 if self.nb<self.n else 2,
                bisect.bisect_right((35,50,80),self.depth))
    def signal(self): return self.u>=3 and 4*self.u >= 3*self.nb


def observations(table,proof,start,end):
    clocks=defaultdict(list); books={}; stats=Counter()
    for mint, secs in table.items():
        witness=proof.get(mint)
        if witness is None:
            stats['no_quote_proof_mints']+=1
            continue
        pa,pb=witness; quotes=[]; windows=set(); last_order=(-1,-1)
        # Conflicting programs observed for a supposedly single curve quarantine prospectively.
        from breadth_archive import TOPIC
        quarantine=min((r.a for es in secs.values() for r in es if r.topic!=TOPIC),default=10**18)
        for b, es in sorted(secs.items()):
            if b<=pb or b+2<=pa or b+2>=quarantine: continue
            visible=ordered_visible(es,b+2)
            if visible:
                current=(visible[-1].slot, visible[-1].ix if visible[-1].ix is not None else -1)
                if current>last_order:
                    quotes.append((b+2,visible[-1]));last_order=current
                else: stats['stale_or_reversed_quotes_rejected']+=1
            windows.add((b//10+1)*10)
        quotes.sort(key=lambda t:t[0])
        books[mint]=([q[0] for q in quotes],[q[1] for q in quotes])
        for E in windows:
            if E-40<start or E-40<pa or E+1>end-20 or E+1>=quarantine:
                stats['warmup_or_boundary_mint_bars']+=1; continue
            now=E+1; recent=[]; prior=[]; good=True
            for b in range(E-40,E):
                rows=ordered_visible(secs.get(b,()),now)
                if rows is None:
                    good=False; break
                (recent if b>=E-10 else prior).extend(rows)
            if not good:
                stats['ambiguous_or_invalid_lookback_mint_bars']+=1; continue
            buys=[x.who for x in recent if x.buy]
            if not prior or len(recent)<4 or len(buys)<3: continue
            u=len(set(buys)-{x.who for x in prior if x.buy})
            clocks[now].append(Bar(mint,len(recent),len(buys),u,recent[-1].vs/UNIT))
    return clocks,books,dict(stats)


def select(clocks):
    unmatched=[]; slots=[]; raw=0; strat=Counter(); activity_gaps=[]; flow_gaps=[]; depth_gaps=[]
    for t,bars in sorted(clocks.items()):
        candidates=[b for b in bars if b.signal()]
        if not candidates: continue
        raw+=len(candidates)
        winner=max(candidates,key=lambda b:(b.u/b.nb,b.u,b.mint))
        pool=[b for b in bars if b.stratum()==winner.stratum()]
        others=sorted([b for b in pool if b.mint!=winner.mint],key=lambda b:b.mint)
        if not others:
            unmatched.append((t,winner.mint)); continue
        fixed=max(pool,key=lambda b:(b.nb/b.n,b.nb,b.mint))
        slots.append((t,winner.mint,[b.mint for b in others],fixed.mint))
        strat[len(others)]+=1
        for b in others:
            activity_gaps.append(abs(b.n-winner.n));flow_gaps.append(abs(b.nb/b.n-winner.nb/winner.n))
            depth_gaps.append(abs(b.depth-winner.depth))
    return slots,unmatched,dict(raw_mint_signals=raw,signal_clocks=len(slots)+len(unmatched),
        matched=len(slots),unmatched=len(unmatched),n_alternatives_hist=dict(sorted(strat.items())),
        fixed_equals_candidate=sum(c==f for _,c,_,f in slots),
        distinct_matched_winners=len({m for _,m,_,_ in slots}),distinct_matched_random_pool=len({m for _,_,pool,_ in slots for m in pool}),
        match_pair_median_absolute_gap=[float(median(a)) if a else None for a in (activity_gaps,flow_gaps,depth_gaps)])


def ceil_bps(v,b): return (v*b+9999)//10000


def buy(e, slip):
    """Integer raw-token constant product quote. Candidate and controls use identical fills."""
    lo,hi=0,BUDGET+1
    while lo+1<hi:
        x=(lo+hi)//2
        if x+ceil_bps(x,max(95,e.fb))+ceil_bps(x,max(30,e.cb))<=BUDGET: lo=x
        else: hi=x
    x=lo; p,c=ceil_bps(x,e.fb),ceil_bps(x,e.cb)
    raw=e.vt*x//(e.vs+x)
    if raw<=0 or raw>e.rt: return None
    qty=raw*(10000-slip)//10000
    if qty<=0: return None
    return qty,(p,c,ceil_bps(x,max(95,e.fb))+ceil_bps(x,max(30,e.cb))-p-c,x-raw*e.vs/e.vt,(raw-qty)*e.vs/e.vt)


def sell(e,qty,slip):
    v=e.vs*qty//(e.vt+qty)
    if v<=0 or v>e.rs: return None
    after=v*(10000-slip)//10000; p,c=ceil_bps(after,e.fb),ceil_bps(after,e.cb)
    addon=ceil_bps(after,max(95,e.fb))+ceil_bps(after,max(30,e.cb))-p-c
    out=after-p-c-addon
    if out<=0: return None
    return out,(p,c,addon,qty*e.vs/e.vt-v,v-after)


@dataclass(frozen=True)
class Outcome:
    status:str; t:int; mint:str; end:int; entry:int|None=None; sold:int|None=None
    buy_cost:float=0.; proceeds:float=0.; net_buy:float=0.; frictions:tuple=()
    @property
    def pnl(self): return self.proceeds-self.buy_cost if self.status=='priced' else 0.
    @property
    def stress(self): return self.pnl if self.status=='priced' else -self.buy_cost if self.status=='unknown' else 0.


def execute(books,mint,t,params):
    bd,sd,slippage,network=params
    times,events=books.get(mint,([],[]))
    def fills(lo,hi,fn):
        i=bisect.bisect_left(times,lo)
        while i<len(times) and times[i]<=hi:
            filled=fn(events[i])
            if filled is not None: return times[i],filled
            i+=1
        return None,None
    entry,got=fills(t+bd,t+bd+2,lambda e:buy(e,slippage))
    if entry is None: return Outcome('no_entry',t,mint,t+bd+2)
    qty,bparts=got
    # Stake fixed, plus buy network fee; one lamport quote rounding is bounded conservatively.
    cash_out=STAKE+network*FX
    sold,res=fills(entry+5+sd,entry+5+sd+3,lambda e:sell(e,qty,slippage))
    base_fr=tuple(v*FX for v in bparts)+(network*FX,)
    if sold is None:
        return Outcome('unknown',t,mint,entry+5+sd+3,entry,None,cash_out,0.,network*FX,base_fr)
    gross,debits=res
    return Outcome('priced',t,mint,sold,entry,sold,cash_out,(gross-network)*FX,network*FX,
                   base_fr+tuple(v*FX for v in debits)+(network*FX,))


def account(offers, trace=False, reserve_cost=STAKE+130000*FX):
    cash=INITIAL; busy=-1; locked=0.; known=0.; peak=cash; dd=0.; equity=INITIAL; eqmax=equity; dd_equity=0.
    done=[]; pr=[]; costs=np.zeros(12); counts=Counter(); held=[]
    def settle(amount):
        nonlocal cash,peak,dd
        cash+=amount; peak=max(peak,cash); dd=max(dd,1-cash/peak)
    def mark(amount):
        nonlocal equity,eqmax,dd_equity
        equity+=amount;eqmax=max(eqmax,equity);dd_equity=max(dd_equity,1-equity/eqmax)
    for o in offers:
        counts['signals']+=1
        if locked or o.t<=busy:
            counts['blocked_position']+=1; continue
        if cash+1e-12<reserve_cost:
            counts['blocked_budget']+=1;continue
        counts['attempts']+=1;busy=o.end
        if trace: done.append([o.t,o.mint,o.status,o.entry,o.sold,round(o.pnl,7) if o.sold else None])
        if o.status=='no_entry':
            counts['no_entry']+=1;continue
        counts['buys']+=1; settle(-o.buy_cost)
        costs[:len(o.frictions)]+=o.frictions
        if o.status=='unknown':
            counts['unknown']+=1; locked+=STAKE; mark(-o.buy_cost); held.append(o.end-o.entry)
        else:
            counts['priced']+=1; known+=o.pnl; settle(o.proceeds); mark(o.pnl); pr.append(o.pnl); held.append(o.sold-o.entry)
    return {**{k:counts[k] for k in ('signals','attempts','blocked_position','blocked_budget','no_entry','buys','priced','unknown')},
            'cash':round(cash,8),'known':round(known,8),'locked_principal':locked,
            'stress':round(cash-INITIAL,8),'dd_available_cash':dd,'dd_settled_zero_recovery':dd_equity,
            'unknown_entry_network':round(known-(cash-INITIAL)-locked,8),
            'best_priced_pnl':max(pr) if pr else None,
            'stress_without_best':cash-INITIAL-max(0.,max(pr, default=0.)),
            'buy_protocol_creator_modeled_extra_impact_slip_network_sell_same':[round(float(x),8) for x in costs],
            **({'decisions':done} if trace else {})}


def paired(slots,look):
    blocks=defaultdict(list); x=[]
    for t,m,others,_ in slots:
        diff=look[t,m].stress-sum(look[t,a].stress for a in others)/len(others)
        blocks[t//300].append(diff); x.append(diff)
    if not x: return {'opportunities':0,'blocks':0,'avg':None,'interval':None}
    a=np.array([[len(v),sum(v)] for v in blocks.values()]); rng=np.random.default_rng(19123)
    samples=a[rng.integers(len(a),size=(4000,len(a)))].sum(axis=1)
    return {'opportunities':len(x),'blocks':len(a),'avg':float(np.mean(x)),
            'interval':np.quantile(samples[:,1]/samples[:,0],[.025,.975]).tolist() if len(a)>1 else None,
            'leave_one_block_out':[float((a[:,1].sum()-s)/(a[:,0].sum()-n)) for n,s in a] if len(a)>1 else []}


def study(table,proof,qa):
    start,end=qa['utc_epoch_range'];d,books,filtered=observations(table,proof,start,end)
    slots,unmatched,sel=select(d); out={'filter':filtered,'selection':sel,'scenarios':{}}
    capture=None
    for name,p in SCENARIOS.items():
        look={}
        def get(t,m):
            if (t,m) not in look: look[t,m]=execute(books,m,t,p)
            return look[t,m]
        full=sorted([(t,m) for t,m,_,_ in slots]+unmatched)
        cost=STAKE+p[3]*FX
        raw=account([get(t,m) for t,m in full],reserve_cost=cost)
        hoc=account([get(t,m) for t,m,_,_ in slots],True,reserve_cost=cost)
        fixed=account([get(t,f) for t,_,_,f in slots],reserve_cost=cost)
        randoms=[]
        for t,_,opt,_ in slots:
            for m in opt: get(t,m)
        for seed in range(14000,14400):
            rng=random.Random(seed)
            chosen=[get(t,rng.choice(opt)) for t,_,opt,_ in slots]
            randoms.append(account(chosen,reserve_cost=cost))
        random_metrics={k:float(median(a[k] for a in randoms)) for k in ('signals','attempts','buys','priced','unknown','no_entry','known','cash','stress','locked_principal','dd_available_cash','dd_settled_zero_recovery')}
        random_metrics['terminal_stress_q025_q975']=np.quantile([a['stress'] for a in randoms],[.025,.975]).tolist()
        u=[get(t,m) for t,m,_,_ in slots]
        diag=Counter(v.status for v in u)
        out['scenarios'][name]={'full_candidate':raw,'candidate':{k:v for k,v in hoc.items() if k!='decisions'},'fixed':fixed,
                'wait':account([]),'random_median':random_metrics,'cash_delta_vs_random_median':hoc['cash']-random_metrics['cash'],
                'account_random_draws':400,'per_opportunity_paired_diagnostic':paired(slots,look),
                'independent_opportunity_candidate_funnel':dict(diag)}
        if name=='base':
            points=hoc['decisions']
            rec=next((x for x in points if x[3] is not None),points[0] if points else None)
            if rec:
                t,m,*_=rec; ticks,events=books[m]
                st=bisect.bisect_left(ticks,t-35); en=bisect.bisect_right(ticks,t+25)
                # Rebase raw quote so no assumptions on token market cap/decimals.
                rel=events[st].vs/events[st].vt if st<len(events) else 1
                capture={'mint':m,'decision_epoch':t,'row':rec,
                         'quotes':[[k,round((e.vs/e.vt)/rel*100,5)] for k,e in zip(ticks[st:en],events[st:en])]}
    out['example']=capture
    return out


def svg_chart(example,path):
    import html
    if not example: return
    q=example['quotes']; t,m,status,b,s,_=example['row']; x0=t-35; x1=t+25
    vals=[r[1] for r in q] or [100];lo=min(vals)*.997;hi=max(vals)*1.003
    def x(v): return 62+740*(v-x0)/(x1-x0)
    def y(v): return 215-150*(v-lo)/(hi-lo)
    ys=[lo,(hi+lo)/2,hi]; colors=['#243858','#196b4a','#a43d35']
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="320" viewBox="0 0 840 320"><style>text{font:13px sans-serif;fill:#16243b}</style><rect width="100%" height="100%" fill="#f3f5f8"/>',
           '<text x="20" y="24" style="font-size:19px;font-weight:bold">BR-01 · сигнал, модельная покупка и продажа</text>',
           f'<text x="20" y="45">{html.escape(m)} · котировка кривой (первый отсчёт = 100)</text>']
    for v in ys: parts.append(f'<path d="M58 {y(v)} H809" stroke="#d4dbe3"/><text x="4" y="{y(v)+4}">{v:.1f}</text>')
    # Gaps are explicitly broken instead of treating absent quotes as executable plateaus.
    for i,(k,v) in enumerate(q):
        if i and k-q[i-1][0]<=2: parts.append(f'<path d="M{x(q[i-1][0])} {y(q[i-1][1])} L{x(k)} {y(v)}" fill="none" stroke="#697e92" stroke-width="2"/>')
        parts.append(f'<circle cx="{x(k)}" cy="{y(v)}" r="2" fill="#546b83"/>')
    for i,(name,at) in enumerate((('Сигнал',t),('Демо-покупка',b),('Демо-продажа',s))):
        color=colors[i]
        if at is not None:
            parts.append(f'<path d="M{x(at)} 62 V216" stroke="{color}" stroke-width="2" stroke-dasharray="4 3"/>')
            if i:
                vv=next((v for k,v in q if k==at),None)
                if vv is not None: parts.append(f'<circle cx="{x(at)}" cy="{y(vv)}" r="5" fill="{color}"/>')
        text=f'{name}: '+(datetime.fromtimestamp(at,timezone.utc).strftime('%H:%M:%S') if at is not None else 'нет котировки')
        parts.append(f'<text x="{24+275*i}" y="267" style="fill:{color}">{text}</text>')
    for i in range(-30,26,10): parts.append(f'<text x="{x(t+i)-8}" y="238">{i:+}s</text>')
    pnl = f'{example["row"][-1]:+.4f} USD' if s else 'неизвестен'
    parts.append(f'<text x="23" y="296">23.08.2026 UTC · первый исполненный сопоставленный сигнал · результат сделки: {pnl}</text></svg>')
    Path(path).write_text(''.join(parts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('trades');p.add_argument('txmeta')
    p.add_argument('--october');p.add_argument('--json',required=True);p.add_argument('--chart')
    a=p.parse_args();table,proof,qa=raw_aug(a.trades,a.txmeta); result={'qa_aug':qa,**study(table,proof,qa)}
    if a.october: result['qa_oct']=october_qa(a.october)
    Path(a.json).write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    if a.chart: svg_chart(result['example'],a.chart)
