"""Audit one *existing* single-mint desk's JSONL (paper only). No RPC, keys or orders."""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
CLEAN = dict(profile=20, threshold=10, fill=50, percent=5, losses=3, dd=10,
             delay=2, hold=60, paused=False, capital=20)
SCHEMA = 'single-mint-paper-observation/v1'
ALPH = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
STATES = {'Подключение', 'На связи', 'Переподключение'}


class Invalid(ValueError):
    pass


def require(ok, msg):
    if not ok:
        raise Invalid(msg)


def number(n):
    require(type(n) in (float, int) and math.isfinite(n), 'expected a finite number')
    return n


def integer(n):
    require(type(n) is int and n >= 0, 'expected a nonnegative integer')
    return n


def close(a, b):
    return math.isclose(number(a), number(b), rel_tol=0, abs_tol=1e-8)


def mint(value):
    require(isinstance(value, str) and 32 <= len(value) <= 44 and
            all(c in ALPH for c in value), 'invalid mint')
    result = 0
    for c in value:
        result = result * 58 + ALPH.index(c)
    require((result.bit_length() + 7) // 8 + len(value) - len(value.lstrip('1')) == 32, 'invalid mint length')
    return value


def weights():
    return {name: hashlib.sha256((ROOT / (name + '.npz')).read_bytes()).hexdigest()
            for name in ('multi', 'entry', 'exit')}


def build_id():
    """Fingerprint the observation paths, not a proof of remote executable identity."""
    files=['run.sh','paper.py','feed.py','agent.py','pumpswap.py','controls.py','calibration.py',
           'neural.py','oracle.py','model.py','decisions.py','strategy.py','research/causal_clock/gate.py',
           'research/feedback_train/bridge.py','research/sol_provenance/prove_quote.py']
    if (ROOT/'research/causal_clock/live.py').exists(): files.append('research/causal_clock/live.py')
    hashes={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    return hashlib.sha256(json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def freeze(target):
    return dict(schema=SCHEMA, created_ns=time.time_ns(), mint=mint(target),
                purpose='observe_existing_paper_desk', build_sha256=build_id(), config=CLEAN.copy(), weights_sha256=weights())


def clean_config(cfg):
    return (isinstance(cfg,dict) and cfg==CLEAN and type(cfg['paused']) is bool
            and all(type(cfg[k]) is int for k in ('profile','losses','hold','delay'))
            and all(type(v) in (int,float) for k,v in cfg.items() if k!='paused'))


def check_spec(s):
    require(isinstance(s, dict) and set(s) == {'schema','created_ns','mint','purpose','build_sha256','config','weights_sha256'},
            'unsupported manifest')
    require(s['schema'] == SCHEMA and s['purpose'] == 'observe_existing_paper_desk',
            'only observation manifests accepted')
    require(clean_config(s['config']),
            'unsupported settings for this contract')
    require(s['build_sha256']==build_id(), 'auditor checkout does not match frozen desk build')
    integer(s['created_ns'])
    mint(s['mint'])
    w = s['weights_sha256']
    require(isinstance(w, dict) and set(w) == {'multi','entry','exit'} and
            all(isinstance(h,str) and re.fullmatch('[0-9a-f]{64}',h) for h in w.values()),
            'unsupported weights')


class Account:
    """Independent event accounting, not an outcome inferred from free cash."""
    def __init__(self):
        self.counts = Counter()
        self.state = 'flat'
        self.signal_t=self.buy_t=self.request_t=None
        self.lot = self.pnl = self.dd = 0.
        self.cash = self.peak = 20.
        self.lots = set()
        self.reasons = Counter()

    def observe(self, record, t, target):
        events = record['events']
        require(isinstance(events, list), 'event list absent')
        for ev in events:
            require(type(ev) is list and len(ev) == 4 and type(ev[0]) is int and ev[0] == t
                    and ev[2] == target, 'wrong event clock/mint/shape')
            _, action, _, val = ev
            number(val)
            if action == 'SIGNAL':
                require(self.state == 'flat' and val in (.5,.75,1.), 'signal during locked account or wrong size')
                self.state, self.lot, self.signal_t = 'pending', val, t
                self.lots.add(val)
            elif action == 'CANCEL':
                require(self.state == 'pending' and val == 0 and t>=self.signal_t+CLEAN['delay'], 'invalid cancel')
                self.state, self.lot = 'flat', 0.
            elif action == 'BUY':
                require(self.state == 'pending' and t==self.signal_t+CLEAN['delay'] and close(val, self.lot), 'buy without matching pending signal')
                self.state, self.buy_t, self.request_t = 'open', t, None
                self.cash -= self.lot
            elif action in ('HOLD','EXIT_REQUEST'):
                require(self.state == 'open', 'review without open position')
                if action == 'EXIT_REQUEST':
                    self.state, self.request_t = 'await_exit', t
            elif action == 'SELL':
                require(self.state == 'await_exit' and self.request_t < t <= min(self.request_t+4,self.buy_t+CLEAN['hold'])
                        and val >= -self.lot - 1e-8, 'sale without requested exit or negative proceeds')
                self.cash += self.lot + val
                self.pnl += val
                self.state, self.lot = 'flat', 0.
            elif action == 'UNKNOWN':
                require((self.state=='open' and t>=self.buy_t+CLEAN['hold'] or self.state=='await_exit' and
                         t>=min(self.request_t+4,self.buy_t+CLEAN['hold'])) and close(val,-self.lot), 'invalid unpriced exit')
                self.state = 'unresolved'  # zero recovery is a scenario, not realized P&L
            else:
                raise Invalid('unsupported portfolio event')
            self.counts[action] += 1
        e = record['summary']['execution']
        locked = self.lot if self.state in ('open','await_exit','unresolved') else 0.
        unavailable = self.lot if self.state == 'unresolved' else 0.
        checks = dict(known_pnl=self.pnl, free_cash=self.cash, locked_cost_basis=locked,
                      unresolved_cost_basis=unavailable, stress_writeoff=-unavailable,
                      stress_pnl=self.pnl-unavailable)
        require(all(close(e[k],v) for k,v in checks.items()), 'accounting contradiction: cash/P&L/locked')
        for k,ev in [('priced_count','SELL'),('unknown_count','UNKNOWN'),('cancelled_count','CANCEL')]:
            require(integer(e[k]) == self.counts[ev], 'accounting contradiction: cumulative counts')
        summary = record['summary']
        require(integer(summary['signals'])==self.counts['SIGNAL'] and
                type(summary['open_order']) is bool and summary['open_order']==(self.state!='flat')
                and close(summary['net'], self.pnl), 'inconsistent strict-account summary')
        if unavailable:
            reason = e['unresolved_reason']
            require(isinstance(reason,str) and bool(reason.strip()), 'missing reason for blocked funds')
            self.reasons = Counter({reason:1})
        require(e['unknown_by_reason']==dict(self.reasons), 'inconsistent missing exits')
        pos = record['position']
        if self.state in ('flat','unresolved'):
            require(pos is None, 'duplicate or phantom order')
        else:
            require(isinstance(pos,dict) and pos['mint']==target and close(pos['size'],self.lot)
                    and (pos.get('buy') is None)==(self.state=='pending'), 'invalid pending/open position')
        self.peak = max(self.peak,self.cash)
        self.dd = max(self.dd,1-self.cash/self.peak)

    def report(self):
        locked = self.lot if self.state in ('open','await_exit','unresolved') else 0.
        return dict(state=self.state, signals=self.counts['SIGNAL'], purchases=self.counts['BUY'],
                    priced_exits=self.counts['SELL'], unknown_exits=self.counts['UNKNOWN'],
                    cancels=self.counts['CANCEL'], costs_of_signalled_lots_usd=sorted(self.lots),
                    free_cash_usd=self.cash, locked_cost_basis_usd=locked, priced_pnl_usd=self.pnl,
                    unpriced_reasons=dict(self.reasons), zero_recovery_vs_wait_usd=self.cash-20,
                    free_cash_drawdown_fraction=self.dd)



class TimingBuckets:
    # Upper bounds; constant memory even with heavy activity in a tick.
    bounds=(0, .1, .25, .5, 1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 2000, 5000, 10000)
    def __init__(self):
        self.bins=Counter(); self.n=0; self.maximum=0.
    def add(self,ns):
        from bisect import bisect_left
        ms=ns/1e6
        self.n+=1; self.maximum=max(self.maximum,ms)
        self.bins[bisect_left(self.bounds,ms)]+=1
    def report(self):
        if not self.n: return None
        def percentile(q):
            n=0
            for i in sorted(self.bins):
                n+=self.bins[i]
                if n>=math.ceil(q*self.n):
                    return self.bounds[i] if i<len(self.bounds) else self.maximum
        return dict(n=self.n,p50_upper_ms=percentile(.5),p95_upper_ms=percentile(.95),max_ms=self.maximum)


class Clocks:
    def __init__(self):
        self.ticks=self.missing=self.kept=self.eligible=0
        self.observed=self.admitted=0; self.domain=None
        self.proof=TimingBuckets(); self.handoff=TimingBuckets()
        self.followups=Counter(); self.followups_omitted=0
        self.rejected=Counter()
    def observe(self,row,target,policy_rows):
        if row is None:
            self.missing+=1; return
        from research.causal_clock.gate import stage_at
        require(isinstance(row,dict) and type(row.get('schema')) is int and row['schema']==1,
                'unsupported curve timing record')
        decision=row.get('decision')
        observed,admitted=integer(row['observed']),integer(row['admitted'])
        quotes=row['quotes']
        require(isinstance(quotes,list) and admitted<=observed and len(quotes)<=observed,
                'inconsistent curve timing counts')
        require(admitted==policy_rows and integer(row['details_omitted'])==observed-len(quotes),
                'clock admissions do not match one-mint policy rows or omission count')
        self.ticks+=1; self.kept+=len(quotes); self.observed+=observed; self.admitted+=admitted
        rejected=row['rejected']
        require(isinstance(rejected,dict) and all(isinstance(k,str) for k in rejected),'invalid rejection breakdown')
        require(sum(integer(n) for n in rejected.values())==observed-admitted,'unreconciled quote rejections')
        self.rejected.update(rejected)
        followups=row['followups']
        require(isinstance(followups,list),'invalid late followups')
        for f in followups:
            require(isinstance(f,dict) and isinstance(f.get('reason'),str),'invalid late reason')
            self.followups[f['reason']]+=1  # Never splice late proofs into earlier decisions.
        self.followups_omitted+=integer(row['followups_omitted'])
        if decision is not None:
            require(type(decision) is list and len(decision)==2 and decision[0]==row['clock_id']
                    and isinstance(decision[0],str) and re.fullmatch('[0-9a-f]{32}',decision[0])
                    and type(decision[1]) is int and decision[1]>=0,'invalid decision clock')
            if self.domain is None: self.domain=decision[0]
            require(self.domain==decision[0],'clock changed within session')
        kept_admitted=0
        for trace in quotes:
            require(isinstance(trace,dict) and type(trace.get('eligible')) is bool,'malformed quote trace')
            if not trace['eligible']: continue
            require(trace.get('mint')==target and trace.get('origin')=='live_ws' and trace.get('path')=='queued'
                    and stage_at(trace,decision)=='quote_ready'
                    and trace.get('reason')=='ready' and trace.get('stage')=='quote_ready'
                    and all(isinstance(trace.get(k),str) and re.fullmatch('[0-9a-f]{64}',trace[k])
                            for k in ('evidence_sha256','instruction_quote_id')), 'unsubstantiated quote admission')
            r=trace['received'][1]
            self.proof.add(trace['proof_ready'][1]-r)
            self.handoff.add(trace['published'][1]-r)
            kept_admitted+=1
        require(kept_admitted<=admitted and admitted-kept_admitted<=observed-len(quotes),
                'unreconciled retained admissions')
        self.eligible+=kept_admitted
    def report(self):
        return dict(ticks_with_clock=self.ticks,ticks_without_clock=self.missing,
                    candidates_observed=self.observed if self.ticks else None,
                    admitted=self.admitted if self.ticks else None,
                    retained_traces=self.kept if self.ticks else None,
                    retained_admitted=self.eligible if self.ticks else None,
                    rejections=dict(self.rejected) if self.ticks else None,
                    late_followups=dict(self.followups) if self.ticks else None,
                    late_followups_omitted=self.followups_omitted if self.ticks else None,
                    receipt_to_proof_ms=self.proof.report(),
                    receipt_to_handoff_ms=self.handoff.report())


def load(line):
    require(len(line)<=16*1024*1024,'record exceeds single-mint desk size budget')
    def pairs(xs):
        obj={}
        for k,v in xs:
            require(k not in obj, 'duplicate JSON field')
            obj[k]=v
        return obj
    def invalid(_):
        raise Invalid('nonfinite JSON value')
    return json.loads(line, object_pairs_hook=pairs, parse_constant=invalid)


def audit(spec, lines):
    check_spec(spec)
    it = iter(lines)
    h = load(next(it, 'null'))
    require(isinstance(h,dict) and h.get('type')=='session' and type(h.get('schema')) is int
            and h['schema']==1, 'unsupported or absent session header')
    require(h['mint']==spec['mint'] and integer(h['created_ns'])>=spec['created_ns']
            and h['weights_sha256']['20']==spec['weights_sha256']
            and isinstance(h['session_id'], str) and re.fullmatch('[0-9a-f]{32}',h['session_id']),
            'recording predates manifest, mint or weights mismatch')
    book = Account(); clocks=Clocks()
    first=last=None; prev_status=None; prev_wall=h['created_ns']
    ticks=missing=disconnects=ticks_with_rows=rows=0
    statuses=Counter(); writes=[]
    for i, line in enumerate(it, 2):
        try:
            r=load(line)
            require(isinstance(r,dict) and r.get('type')=='tick', 'unsupported record (expected one session of ticks)')
            t=integer(r['t'])
            require(last is None or t>last, 'duplicate or reversed tick')
            wall=integer(r['recorded_ns'])
            require(wall>=prev_wall,'journal wall clock reversed')
            cfg=r['config']
            require(clean_config(cfg),
                    'settings changed / contract not comparable')
            status=r['status']
            require(status in STATES,'unsupported link status')
            require(isinstance(r['trades'], list), 'missing observed trades')
            if first is None: first=t
            if last is not None: missing += t-last-1
            if status=='Переподключение' and prev_status!=status: disconnects+=1
            statuses[status]+=1
            ticks_with_rows += bool(r['trades']); rows += len(r['trades'])
            # UTC wall time of journal write minus *local* close of the numbered bucket.
            writes.append(round((wall-(t+1)*1_000_000_000)/1e6,3))
            clocks.observe(r.get('curve_clock'),spec['mint'],len(r['trades']))
            book.observe(r['profiles']['20'],t,spec['mint'])
            ticks+=1; last=t; prev_status=status; prev_wall=wall
        except (ValueError, KeyError, TypeError, OverflowError) as err:
            raise Invalid(f'line {i}: {err}') from err
    require(ticks>0, 'no complete ticks')
    sorted_w=sorted(writes)
    lag={p:sorted_w[max(0,math.ceil(frac*ticks)-1)] for p,frac in [('p50',.5),('p95',.95),('max',1)]}
    limits=['No independent holdout acceptance in this audit.',
            'Reference desk permits $0.50/$0.75/$1 with default 2 s delay; not the fixed $0.75 candidate.']
    if clocks.missing: limits.append('Receipt/decode/proof traces missing on one or more ticks.')
    if missing: limits.append('Missing integer tick(s); coverage unknown.')
    if statuses.get('Переподключение'): limits.append('Transport reported reconnecting.')
    if not rows: limits.append('No curve rows in decision buckets: not proof of market silence or of zero raw notifications.')
    if not book.counts['SELL']: limits.append('No priced round trip.')
    if book.state!='flat': limits.append('Pending, open or unresolved terminal state; no fictional final exit.')
    if min(writes)<0: limits.append('Negative write offset; wall-second timing must not be used as latency.')
    return dict(audit='consistent_observation_only',candidate_live_paper_eligible=False,
                prerequisites=dict(frozen_reference_config='matched_each_tick',paper_account='reconciled',
                    receipt_proof_telemetry=('some_admitted_measured' if clocks.eligible else 'not_observed'),
                    coverage=('known_local_gap' if missing or statuses.get('Переподключение') else 'not_proven_complete'),
                    candidate_order_contract='different_from_reference',independent_holdout='not_validated_here'),
                order_submission='not_implemented',build_sha256=spec['build_sha256'],session_id=h['session_id'],mint=h['mint'],
                ticks=ticks,first_tick=first,last_tick=last,missing_integer_tick_seconds=missing,
                observed_reconnect_runs=disconnects,status_ticks=dict(statuses),
                curve_buckets_with_rows=ticks_with_rows,curve_rows=rows,ledger=book.report(),
                bucket_end_to_journal_ms=lag,
                curve_clock=clocks.report(),websocket_delivery_loss=None,order_fill_latency_ms=None,
                limitations=limits)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='command',required=True)
    f=s.add_parser('freeze'); f.add_argument('--mint',required=True); f.add_argument('--out',required=True,type=Path)
    a=s.add_parser('audit'); a.add_argument('--frozen',required=True,type=Path); a.add_argument('journal',type=Path)
    args=p.parse_args(argv)
    try:
        if args.command=='freeze':
            frozen=freeze(args.mint)
            with args.out.open('x',encoding='utf-8') as fp:
                json.dump(frozen,fp,ensure_ascii=False,indent=2,allow_nan=False); fp.write('\n')
            print('Saved non-overwriting observation manifest:',args.out)
        else:
            spec=load(args.frozen.read_text(encoding='utf-8'))
            with args.journal.open(encoding='utf-8') as fp:
                result=audit(spec,fp)
            print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as exc:
        print(json.dumps(dict(audit='refused',candidate_live_paper_eligible=False,error=str(exc)),
                         ensure_ascii=False),file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    raise SystemExit(main())
