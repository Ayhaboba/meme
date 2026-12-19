"""Per-run, bounded as-of admission for the real paper feed. Never sends orders.

WS rows remain observations. A worker checks exact finalized transaction data;
only its consumer on the feed's event loop may publish a proved row. An older
bucket is never reopened, even to insert a genuine subsequently proven quote.
"""
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from time import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from .gate import RunClock, stage_at
from research.feedback_train.bridge import verify_quote

MAX_IN_FLIGHT = 2
MAX_LOOKUPS_SECOND = 2
MAX_BUFFER = 1024
MAX_DETAILS = 128
TIMING_SAMPLES = 512
NS = 1_000_000_000


def trusted_transport(url, secure, local):
    p = urlsplit(url)
    return bool(p.hostname and (p.scheme == secure or
                (p.scheme == local and p.hostname in ('localhost','127.0.0.1','::1'))))


class ProofRPCError(ValueError):
    """Report only a fixed reason code; never save server messages or URLs."""


def finalized_lookup(endpoint, signature):
    body = json.dumps({'jsonrpc':'2.0','id':1,'method':'getTransaction', 'params':
        [signature, {'encoding':'jsonParsed','commitment':'finalized','maxSupportedTransactionVersion':0}]}).encode()
    req = Request(endpoint, data=body, headers={'Content-Type':'application/json'})
    try:
        with urlopen(req, timeout=.65) as response:
            if response.geturl() != endpoint: raise ProofRPCError('rpc_http_redirect')
            data = response.read(4 * 1024**2 + 1)
    except HTTPError as exc:
        # Keep only a valid numeric status, not an arbitrary message or URL.
        status = exc.code
        raise ProofRPCError(f'rpc_http_{status}' if type(status) is int and 400 <= status <= 599
                            else 'rpc_http_other') from None
    except TimeoutError:
        raise ProofRPCError('rpc_timeout') from None
    except URLError as exc:
        code = 'rpc_timeout' if isinstance(exc.reason, TimeoutError) else 'rpc_transport'
        raise ProofRPCError(code) from None
    except OSError:
        raise ProofRPCError('rpc_transport') from None
    if len(data) > 4 * 1024**2:
        raise ProofRPCError('rpc_oversize_response')
    try:
        result = json.loads(data)
    except (ValueError, RecursionError):
        raise ProofRPCError('rpc_malformed_response') from None
    if not isinstance(result,dict) or result.get('id') != 1:
        raise ProofRPCError('rpc_malformed_response')
    if result.get('error') is not None:
        err = result['error']
        code = err.get('code') if isinstance(err,dict) else None
        if type(code) is not int:
            raise ProofRPCError('rpc_malformed_response')
        raise ProofRPCError('rpc_version_unsupported' if code == -32015 else 'rpc_json_error')
    if 'result' not in result or (result['result'] is not None and not isinstance(result['result'],dict)):
        raise ProofRPCError('rpc_malformed_response')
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
        self.attempts_started = 0
        self.total = Counter()
        self.reasons = Counter()
        self.rpc_outcomes = Counter()
        self.rpc_timings = deque(maxlen=TIMING_SAMPLES)
        self.proof_timings = deque(maxlen=TIMING_SAMPLES)
        self.closed_seconds = self.peak_candidates = 0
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
        start = self.clock.stamp()
        try:
            rpc = self.lookup(packet[3])
        except ProofRPCError as exc:
            code = str(exc)
            end = self.clock.stamp()
            return None, None, code, code, start, end, None
        except (OSError,ValueError,TypeError,KeyError,IndexError,RecursionError):
            end = self.clock.stamp()
            return None, None, 'rpc_failure', 'rpc_failure', start, end, None
        end = self.clock.stamp()
        if not isinstance(rpc,dict) or not isinstance(rpc.get('result'),dict):
            reason = 'finalized_transaction_unavailable'
            return None, None, reason, reason, start, end, None
        slot = rpc['result'].get('slot')
        proof_slot = slot if type(slot) is int and slot >= 0 else None
        reject = []
        try:
            q = verify_quote(mint,packet,rpc,diagnostic=reject.append)
        except Exception:
            return None, None, 'proof_worker_failure', 'rpc_body', start, end, proof_slot
        return (q, self.clock.stamp() if q else None,
                'proved' if q else (reject[0] if reject else 'no_exact_finalized_sol_proof'), 'rpc_body', start, end, proof_slot)

    def proof_stats(self):
        def stats(values):
            values = sorted(values)
            def percentile(p):
                return round(values[max(0,(len(values)*p+99)//100-1)] / 1_000_000, 2)
            return {'p50_ms':percentile(50),'p90_ms':percentile(90),'p99_ms':percentile(99)}
        return dict(submitted=self.attempts_started,completed=sum(self.rpc_outcomes.values()),
                    inflight=self.inflight, outcomes=dict(self.rpc_outcomes),
                    timing_samples=len(self.rpc_timings),
                    receipt_to_start=stats(v[0] for v in self.rpc_timings) if self.rpc_timings else None,
                    duration=stats(v[1] for v in self.rpc_timings) if self.rpc_timings else None,
                    proof_timing_samples=len(self.proof_timings),
                    receipt_to_proof=stats(self.proof_timings) if self.proof_timings else None)

    def candidate_rates(self):
        return dict(closed_seconds=self.closed_seconds,
                    mean=round(self.total['observed']/self.closed_seconds,3) if self.closed_seconds else None,
                    peak=self.peak_candidates)

    def _publish(self, row, future):
        self.inflight -= 1
        attempt = {}
        # A post-deadline read counts only here. It cannot change the gate result.
        try:
            q, proof_ready, outcome, rpc_outcome, start, end, proof_slot = future.result()
        except Exception:
            q, proof_ready, outcome = None,None,'proof_worker_failure'
            self.rpc_outcomes['proof_worker_failure'] += 1
        else:
            self.rpc_outcomes[rpc_outcome] += 1
            if row['audit']['received'][0] == start[0] == end[0]:
                wait, duration = start[1]-row['audit']['received'][1], end[1]-start[1]
                if wait >= 0 and duration >= 0:
                    self.rpc_timings.append((wait,duration))
                    if proof_ready is not None and proof_ready[0] == start[0] and proof_ready[1] >= end[1]:
                        self.proof_timings.append(proof_ready[1] - row['audit']['received'][1])
            attempt.update(lookup_started=start,lookup_finished=end,rpc_outcome=rpc_outcome,proof_slot=proof_slot)
        # Publication is observed on the consuming event loop, not in the RPC worker.
        published = self.clock.stamp() if q is not None else None
        if row['closed']:
            self._audit(row, dict(proof_ready=proof_ready,published=published,proof_outcome=outcome,
                                  reason='completed_after_close' if q else 'unproved_after_close', **attempt))
            return
        row['audit'].update(attempt)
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
            self.calls += 1; self.inflight += 1; self.attempts_started += 1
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
        self.closed_seconds += 1
        self.peak_candidates = max(self.peak_candidates,observed)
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
