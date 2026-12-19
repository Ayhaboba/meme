"""One-mint, read-only adapter for prospective independent paper WAIT trials."""
import json
from pathlib import Path
from queue import Queue
from threading import Event, Thread
import time
from urllib.request import Request, urlopen
import uuid

from .shadow import NS, POLICY, SCHEMA, Shadow, digest
from ..sol_provenance.prove_quote import proof

RPC = 'https://api.mainnet-beta.solana.com'
MAX_BYTES = 4 * 1024**2
QUEUE_SIZE = 64
MAX_QUOTE_AGE = POLICY['quote_max_age_ns']


def get_finalized(signature):
    body = json.dumps(dict(jsonrpc='2.0', id=1, method='getTransaction',
                           params=[signature, dict(encoding='jsonParsed', commitment='finalized',
                                                   maxSupportedTransactionVersion=0)])).encode()
    req = Request(RPC, data=body, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=.6) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError('oversized getTransaction')
    return json.loads(payload)


def verify_quote(mint, packet, rpc, *, diagnostic=None):
    """The caller obtained RPC over trusted HTTPS in this session, not from disk."""
    def reject(code):
        if diagnostic is not None:
            diagnostic(code)
        return None

    from feed import trades
    rx, wall, slot, signature, logs = packet
    try:
        # Exact agreement with the WS transaction is necessary; a denomination
        # witness for a different event may not price this one.
        if rpc['result']['meta']['logMessages'] != logs:
            return reject('proof_logs_mismatch')
        native_rows = []
        found = [row for m, row in trades(logs, wall, native_rows=native_rows) if m == mint]
        if len(found) != 1:
            return reject('proof_trade_count')
        row = found[0]
        tx = rpc['result']
        version = tx.get('version')
        if 'version' in tx and not (version == 'legacy' or type(version) is int and version in (0, 1)):
            return reject('proof_unverified_rpc_version')
        p = proof(rpc, mint=mint, slot=slot, signature=signature, side='buy' if row[2] else 'sell')
        if p['asset'] != 'SOL':
            return reject('proof_'+p['reason'])
        if version == 1 and p['instruction'] != 'sell_v3':
            return reject('proof_unverified_rpc_version')
        if p['instruction'] == 'sell_v3' and (p['user'] != row[1] or native_rows.count((mint,row)) != 1):
            return reject('proof_sell_v3_event_mismatch')
        qid = digest([slot, signature, p['outer_instruction'], p['inner_instruction'], mint])
        return dict(mint=mint, venue='pump_curve', asset='SOL', slot=slot, signature=signature,
                    outer_instruction=p['outer_instruction'], inner_instruction=p['inner_instruction'],
                    quote_identity_sha256=qid, proof_sha256=p['evidence_sha256'],
                    reserve_sol=row[-2], reserve_token=row[-1], quote_received_ns=rx)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return reject('proof_local_parse_error')


class Consumer:
    """Worker state machine; testable without wall time or network."""
    def __init__(self, sink, mint, lookup, clock, poisoned):
        self.sink, self.mint, self.lookup, self.clock, self.poisoned = sink, mint, lookup, clock, poisoned
        self.online = False
        self.gapped = False
        self.usable_since = 0
        self.last_slot = None
        self.reason = 'startup: no verified quote'
        self.send('gap_start', reason=self.reason)
        self.gapped = True

    def send(self, kind, **fields):
        when = self.clock()
        ingress = self.clock()
        self.sink.push(dict(schema=SCHEMA, clock_id=self.sink.clock_id, kind=kind,
                            id=uuid.uuid4().hex, mono_ns=when, **fields), ingress)
        return ingress

    def gap(self, reason):
        self.reason = reason
        if not self.gapped:
            self.send('gap_start', reason=reason)
            self.gapped = True

    def handle(self, kind, payload):
        if self.poisoned.is_set():
            self.gap('queue overflow')
            if kind != 'decision':
                return
        if kind == 'decision':
            observed_ns, features, model, schema, profile = payload
            age = self.clock()-observed_ns
            if age < 0:  # no comparable ordering, not a valid prospective decision
                self.gap('WAIT from future or clock mismatch')
                return
            veto = None
            if age > MAX_QUOTE_AGE:
                self.gap('WAIT reached observer after freshness deadline')
                veto = 'late_at_ingress'
            elif not self.online or self.gapped or observed_ns < self.usable_since:
                veto = 'gap_at_decision'
            self.send('decision', mint=self.mint, action='WAIT', features=features,
                      model_sha256=model, feature_sha256=schema, profile=profile,
                      decision_observed_ns=observed_ns, admission_veto=veto)
            return
        if kind == 'online':
            self.online = True
            return
        if kind == 'offline':
            self.online = False
            self.gap('feed disconnected or migrated')
            return
        if not self.online:
            return
        if kind == 'quote':
            rx, _, slot, signature, _ = payload
            fresh = 0 <= self.clock()-rx <= MAX_QUOTE_AGE
            if not fresh:
                self.gap('quote arrived too late or clock mismatch')
                return
            if type(slot) is not int or (self.last_slot is not None and slot < self.last_slot):
                self.gap('unknown or regressed quote slot')
                return
            try:
                quote = verify_quote(self.mint, payload, self.lookup(signature))
            except (OSError, ValueError, TimeoutError):
                quote = None
            ready = self.clock()
            if self.poisoned.is_set():
                self.gap('queue overflow')
                return
            if not 0 <= ready-rx <= MAX_QUOTE_AGE:
                self.gap('proof completed after quote freshness deadline')
                return
            if quote is None:
                self.gap('exact finalized SOL proof unavailable')
                return
            self.last_slot = slot
            # This runner admits no trials until the first usable quote after
            # startup, reconnect, ambiguity or missing proof.
            recovered = self.gapped
            if recovered:
                self.send('gap_end')
                self.gapped = False
            ingress = self.send('quote', proof_ready_ns=ready, **quote)
            if recovered:
                # A WAIT produced during a blocked lookup cannot benefit from its later proof.
                self.usable_since = ingress
        elif kind == 'watermark' and not self.gapped:
            self.send('watermark')


class Bridge:
    def __init__(self, mint, path):
        path = Path(path)
        if path.suffix != '.sqlite' or path.exists():
            raise ValueError('--shadow-wait requires a new .sqlite path for this run')
        self.mint, self.path = mint, path
        self.clock_id = uuid.uuid4().hex
        self.queue = Queue()  # cap the high-rate feed; keep the low-rate WAIT denominator
        self.failed = Event()
        self.poisoned = Event()
        self.diagnostic = 'starting'
        Thread(target=self._work, name='wait-shadow', daemon=True).start()

    def queue_event(self, kind, payload=None):
        if self.failed.is_set():
            return  # storage failure; explicitly incomplete, not evidence of no WAITs
        if not self.poisoned.is_set() and self.queue.qsize() >= QUEUE_SIZE:
            self.poisoned.set()
            self.diagnostic = 'coverage gap: quote backlog; WAIT accounting only'
            self.queue.put_nowait(('overflow', None))
        # One feed producer; once overloaded, no more raw packets or network lookups.
        # The monitor emits at most one explicit WAIT per tick for the selected mint.
        if not self.poisoned.is_set() or kind == 'decision':
            self.queue.put_nowait((kind, payload))

    def _work(self):
        sink = None
        try:
            sink = Shadow(self.path, self.clock_id)
            consumer = Consumer(sink, self.mint, get_finalized, time.monotonic_ns, self.poisoned)
            while True:
                consumer.handle(*self.queue.get())
                self.diagnostic = ('coverage gap: quote backlog; WAIT accounting only' if self.poisoned.is_set()
                                   else consumer.reason if consumer.gapped else 'observing')
        except Exception as exc:
            self.failed.set()
            self.diagnostic = 'coverage incomplete: observer stopped (' + type(exc).__name__ + ')'
        finally:
            if sink is not None:
                sink.close()
