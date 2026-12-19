"""Per-run, bounded as-of admission for the real paper feed. Never sends orders.

WS rows remain observations. A worker checks exact finalized transaction data;
only its consumer on the feed's event loop may publish a proved row. An older
bucket is never reopened, even to insert a genuine subsequently proven quote.
"""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from time import time
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from .gate import RunClock, stage_at
from research.feedback_train.bridge import verify_quote

MAX_IN_FLIGHT = 2
MAX_LOOKUPS_SECOND = 2
MAX_BUFFER = 1024
MAX_DETAILS = 128
NS = 1_000_000_000


def trusted_transport(url, secure, local):
    p = urlsplit(url)
    return bool(p.hostname and (p.scheme == secure or
                (p.scheme == local and p.hostname in ('localhost','127.0.0.1','::1'))))


def finalized_lookup(endpoint, signature):
    body = json.dumps({'jsonrpc':'2.0','id':1,'method':'getTransaction', 'params':
        [signature, {'encoding':'jsonParsed','commitment':'finalized','maxSupportedTransactionVersion':0}]}).encode()
    req = Request(endpoint, data=body, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=.65) as response:
        if response.geturl() != endpoint: raise ValueError('redirected proof endpoint')
        data = response.read(4 * 1024**2 + 1)
    if len(data) > 4 * 1024**2:
        raise ValueError('oversize')
    result = json.loads(data)
    if not isinstance(result,dict) or result.get('id') != 1 or result.get('error') is not None:
        raise ValueError('no matching RPC result')
    return result


def complete_trace(logs):
    """An outer caller can catch a reverted CPI. Reject even unrelated failures."""
    stack = []
    for line in logs:
        if line == 'Log truncated': return False
        words = line.split()
        if len(words) < 3 or words[0] != 'Program': continue
        pid, op = words[1:3]
        if op == 'invoke':
            if words[3:] != [f'[{len(stack)+1}]']: return False
            stack.append(pid)
        elif op == 'failed:': return False
        elif op == 'success' and (not stack or stack.pop() != pid): return False
    return not stack


class LiveQuotes:
    def __init__(self, lookup, *, clock=None, wall=time, trusted=True):
        self.clock, self.wall, self.lookup = clock or RunClock(), wall, lookup
        self.trusted = trusted
        self.pool = ThreadPoolExecutor(max_workers=MAX_IN_FLIGHT, thread_name_prefix='curve-proof')
        self.inflight = 0
        self.total = Counter()
        self.reasons = Counter()
        self.rows, self.late = [], []
        self.overflow = self.late_overflow = 0
        self.calls = 0
        self.latest_slots = {}  # currently observed highest slot only; strictly bounded
        self.high_slot = -1
        self.saturated_slot = False

    def _audit(self, row, detail):
        if len(self.late) < MAX_DETAILS: self.late.append(dict(detail,quote_id=row['quote_id'],bucket=row['t']))
        else: self.late_overflow += 1

    def _verify(self, mint, packet):
        try: rpc=self.lookup(packet[3])
        except (OSError,ValueError,TypeError,KeyError,IndexError,RecursionError):
            return None,None,'rpc_failure'
        if not isinstance(rpc,dict) or not isinstance(rpc.get('result'),dict):
            return None,None,'finalized_transaction_unavailable'
        q=verify_quote(mint,packet,rpc)
        return (q,self.clock.stamp(),'proved') if q else (None,None,'no_exact_finalized_sol_proof')

    def _publish(self, row, future):
        self.inflight -= 1
        try: q, proof_ready, outcome = future.result()
        except Exception: q, proof_ready, outcome = None,None,'proof_worker_failure'
        # Publication is observed on the consuming event loop, not in the RPC worker.
        published = self.clock.stamp() if q is not None else None
        if row['closed']:
            self._audit(row, dict(proof_ready=proof_ready,published=published,proof_outcome=outcome,
                                  reason='completed_after_close' if q else 'unproved_after_close'))
            return
        if not q:
            row['reason'] = outcome
            return
        a = row['audit']
        if q['mint'] != a['mint'] or q['signature'] != a['signature'] or q['slot'] != a['slot'] or (q['reserve_sol'],q['reserve_token']) != row['tick'][-2:]:
            row['reason'] = 'proof_mismatch'; return
        a.update(verified_for=a['quote_id'],proof_ready=proof_ready,published=published,
                 evidence_sha256=q['proof_sha256'],instruction_quote_id=q['quote_identity_sha256'])
        if int(self.wall()) != row['t']:
            row['reason'] = 'outside_observation_second'
        elif self.high_slot > a['slot']:
            row['reason'] = 'superseded_slot'
        else:
            row['reason'] = 'ready'

    def add(self, loop, selected, packet, received, decoded):
        """Called after full trade decoding on the event loop; no blocking network here."""
        if not selected: return
        _,wall,slot,sig,logs = packet
        counts = Counter(m for m,_ in selected)
        structure_ok = complete_trace(logs)
        for index,(mint,tick) in enumerate(selected):
            if len(self.rows) >= MAX_BUFFER:
                self.overflow += 1
                continue
            qid = hashlib.sha256(json.dumps([slot,sig,mint,index],separators=(',',':')).encode()).hexdigest()
            a = dict(origin='live_ws',path='queued',quote_id=qid,mint=mint,slot=slot,signature=sig,
                     received=received,decoded=decoded,proof_ready=None,published=None,verified_for=None)
            row = dict(t=tick[0],tick=tick,audit=a,quote_id=qid,closed=False,reason='proof_pending')
            self.rows.append(row)
            if not self.trusted: row['reason']='untrusted_transport'; continue
            if type(slot) is not int or slot < 0: row['reason']='no_slot'; continue
            if tick[0] != wall: row['reason']='receipt_bucket_mismatch'; continue
            if not structure_ok: row['reason']='incomplete_or_reverted_trace'; continue
            if counts[mint] != 1: row['reason']='ambiguous_trade'; continue
            if slot < self.high_slot: row['reason']='regressed_slot'; continue
            if slot > self.high_slot:
                self.high_slot=slot; self.latest_slots.clear(); self.saturated_slot=False
            if len(self.latest_slots)>=MAX_BUFFER and mint not in self.latest_slots:
                self.saturated_slot=True
            if self.saturated_slot: row['reason']='slot_capacity'; continue
            prev = self.latest_slots.get(mint)
            if prev is not None and slot == prev[0] and sig != prev[1]:
                # No transaction index in a logsNotification. Invalidate BOTH, not
                # merely the second packet, to avoid inventing within-slot order.
                for prior in self.rows:
                    p=prior['audit']
                    if p['slot']==slot and p['mint']==mint: prior['ambiguous_slot']=True
                row['reason']='ambiguous_slot'; continue
            self.latest_slots[mint]=(slot,sig)
            if self.calls >= MAX_LOOKUPS_SECOND or self.inflight >= MAX_IN_FLIGHT:
                row['reason']='proof_budget'; continue
            self.calls += 1; self.inflight += 1
            future = loop.run_in_executor(self.pool,self._verify,mint,packet)
            future.add_done_callback(lambda f,r=row:self._publish(r,f))

    def close_tick(self, second, *, gap=False):
        decision = self.clock.stamp()
        # Wall clock labels are not used to order evidence. They only veto a
        # catch-up decision (e.g. after a scheduling stall or clock jump).
        fresh_tick = second+1 <= self.wall() < second+2
        rejects = Counter(); accepted = []; details = []
        for row in self.rows:
            row['closed'] = True
            a = row['audit']; reason = row['reason']; stage = stage_at(a,decision)
            if gap: reason = 'connection_gap'
            elif self.overflow: reason = 'bucket_overflow'  # lost rows could supersede earlier states
            elif not fresh_tick or row['t'] != second: reason = 'stale_decision_tick'
            elif row.get('ambiguous_slot'): reason = 'ambiguous_slot'
            elif reason == 'ready' and stage != 'quote_ready': reason = 'clock_order_unproved'
            elif reason == 'ready' and not (0 < decision[1]-a['received'][1] <= 2*NS): reason = 'stale_at_decision'
            eligible = reason == 'ready'
            if eligible: accepted.append((a['published'][1],a['mint'],row['tick']))
            else: rejects[reason] += 1
            if len(details)<MAX_DETAILS: details.append(dict(a,reason=reason,stage=stage,eligible=eligible))
        observed = len(self.rows)+self.overflow
        if self.overflow: rejects['bucket_overflow'] += self.overflow
        self.total.update(observed=observed,admitted=len(accepted),rejected=observed-len(accepted))
        self.reasons.update(rejects)
        report=dict(schema=1,clock_id=self.clock.run_id,decision=decision,observed=observed,admitted=len(accepted),
                    rejected=dict(rejects),quotes=details,details_omitted=observed-len(details),
                    followups=self.late,followups_omitted=self.late_overflow)
        self.rows=[]; self.late=[]; self.overflow=self.late_overflow=self.calls=0
        buckets=defaultdict(list)
        # The first eligible price must be the first one actually made usable,
        # not the first message that happened to arrive at the socket.
        for _,mint,tick in sorted(accepted,key=lambda item:item[0]): buckets[mint].append(tick)
        return buckets,report

    def disconnect(self):
        # Leave the denominator for close_tick. Never re-use a proof across sessions.
        for row in self.rows: row.update(closed=True,reason='connection_gap')
        # Keep observed ordering across reconnect; never lower a previously seen slot.

    def shutdown(self):
        self.disconnect(); self.pool.shutdown(wait=False,cancel_futures=True)
