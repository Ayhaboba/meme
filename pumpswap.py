"""Read-only PumpSwap prints. Verify pool and decimals; never supply AMM rows to curve models.

Schema: pump-fun/pump-public-docs, idl/pump_amm.json, blob d907b16a91f035aeb3c3182bfa0972a91bf23a86.
Prices are executed pool quote/base amounts, not user fee-inclusive fills or virtual reserves.
"""
import asyncio
import base64
import json
import os
import struct
import time
from collections import OrderedDict, deque
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

PROGRAM = 'pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA'
WSOL = 'So11111111111111111111111111111111111111112'
BUY = bytes.fromhex('67f4521f2cf57777')
SELL = bytes.fromhex('3e2f370aa503dc2a')
POOL = bytes.fromhex('f19a6d0411b16dbc')
TOKENS = {'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA',
          'TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb'}


def address(raw):
    alphabet = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
    n, out = int.from_bytes(raw, 'big'), ''
    while n:
        n, i = divmod(n, 58)
        out = alphabet[i] + out
    return '1' * (len(raw) - len(raw.lstrip(b'\0'))) + out


def events(logs, now):
    # Discard data from rolled-back inner instructions, even in a successful tx.
    stack, committed = [], []
    for line in logs:
        f = line.split()
        if len(f) >= 3 and f[0] == 'Program':
            if f[2] == 'invoke':
                if len(f) != 4 or f[3] != '[%d]' % (len(stack) + 1):
                    return []  # incomplete/truncated invocation tree
                stack.append((f[1], [])); continue
            if f[2] in ('success', 'failed:'):
                if not stack or stack[-1][0] != f[1]:
                    return []
                _, rows = stack.pop()
                if f[2] == 'success':
                    (stack[-1][1] if stack else committed).extend(rows)
                continue
        if not stack or stack[-1][0] != PROGRAM or not line.startswith('Program data: '):
            continue
        try:
            raw = base64.b64decode(line[14:], validate=True)
            if len(raw) < 312 or raw[:8] not in (BUY, SELL): continue
            ts, base = struct.unpack_from('<qQ', raw, 8)
            quote, = struct.unpack_from('<Q', raw, 64)
            if abs(now - ts) > 15 or not base or not quote: continue
            # Both event structures share timestamp + 13 u64 then pool/user.
            pool = address(raw[120:152])
            stack[-1][1].append((pool, raw[:8] == BUY, base, quote))
        except (ValueError, struct.error):
            continue
    return committed  # unclosed top-level frames deliberately not committed


def http_endpoint(ws):
    if os.environ.get('SOLANA_HTTP'): return os.environ['SOLANA_HTTP']
    p = urlsplit(ws)
    if p.scheme not in ('ws', 'wss'): raise ValueError('Неверный протокол SOLANA_WS')
    return urlunsplit(('https' if p.scheme == 'wss' else 'http', p.netloc, p.path, p.query, ''))


def decoded(a):
    if not isinstance(a, dict) or a.get('executable') is not False: return b''
    data = a.get('data')
    if not isinstance(data, list) or len(data) != 2 or data[1] != 'base64': return b''
    return base64.b64decode(data[0], validate=True)


def pool_pair(accounts, target):
    p, m = accounts
    if not p or not m: raise ValueError('счёт пока недоступен')
    raw, mint = decoded(p), decoded(m)
    if (p.get('owner') != PROGRAM or len(raw) < 107 or raw[:8] != POOL
            or m.get('owner') not in TOKENS or len(mint) < 82 or mint[45] != 1
            or (len(mint) > 82 and (len(mint) < 166 or mint[165] != 1))):
        return None
    base, quote = address(raw[43:75]), address(raw[75:107])
    if target == WSOL or {base, quote} != {target, WSOL}: return None
    return base == target, mint[44]


def lookup(http, pool, target, slot):
    args = [[pool, target], {'commitment': 'confirmed', 'encoding':'base64', 'minContextSlot':slot}]
    body = json.dumps(dict(jsonrpc='2.0', id=1, method='getMultipleAccounts', params=args)).encode()
    req = Request(http, data=body, headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=4) as response:
        data = response.read((1<<19)+1)
    if len(data) > (1<<19): raise ValueError('слишком большой ответ')
    r = json.loads(data)
    if 'error' in r: raise ValueError('RPC '+str(r['error'].get('code','?')))
    result = r['result']
    if result['context']['slot'] < slot: raise ValueError('данные пула устарели')
    return pool_pair(result['value'], target)


class Market:
    """One selected mint. Bounded async pool lookup; replay verified buffered prints at receipt time."""
    def __init__(self, target, ws, diag, resolver=lookup):
        self.target, self.http, self.diag, self.resolver = target, http_endpoint(ws), diag, resolver
        self.known, self.retry_at, self.tasks, self.pending = OrderedDict(), OrderedDict(), {}, {}
        self.bars = {}  # key is reception second; never create flat bars in quiet seconds
        self.seq = self.count = 0
        self.last = self.pool = None

    def _remember(self, mapping, key, value):
        mapping[key] = value
        mapping.move_to_end(key)
        if len(mapping) > 256: mapping.popitem(last=False)

    def push(self, event, received, slot):
        pool, *fields = event
        self.seq += 1
        item = (int(received), self.seq, *fields)
        if pool in self.known:
            if self.known[pool] is not None: self._add(pool, self.known[pool], item)
            return
        if self.retry_at.get(pool, 0) > time.monotonic():
            self.diag['amm_unverified_dropped'] += 1; return
        if pool not in self.tasks:
            if len(self.tasks) >= 4:
                self.diag['amm_unverified_dropped'] += 1; return
            self.pending[pool] = deque(maxlen=256)
            self.tasks[pool] = asyncio.create_task(asyncio.to_thread(self.resolver, self.http, pool, self.target, slot))
        q = self.pending[pool]
        if len(q) == q.maxlen: self.diag['amm_unverified_dropped'] += 1
        q.append(item)

    def poll(self):
        for pool, task in list(self.tasks.items()):
            if not task.done(): continue
            del self.tasks[pool]
            rows = self.pending.pop(pool)
            try:
                pair = task.result()
            except Exception as exc:
                self.diag['amm_lookup_errors'] += 1
                self.diag['amm_unverified_dropped'] += len(rows)
                self.diag['amm_lookup_status'] = 'Не удалось проверить пул по HTTP RPC: '+type(exc).__name__
                self._remember(self.retry_at, pool, time.monotonic()+8)
                continue
            self._remember(self.known, pool, pair)
            if pair is not None:
                self.diag['amm_lookup_status'] = 'Пара с SOL проверена'
                for item in rows: self._add(pool, pair, item)
            else:
                self.diag['amm_other_pools'] += 1
        self.diag['amm_pending_pools'] = len(self.tasks)

    def _add(self, pool, pair, item):
        # Pin the first verified matching pool for this session; never stitch prices across pools.
        if self.pool is None:
            self.pool = pool
            self.diag['amm_pool'] = pool
        if pool != self.pool:
            self.diag['amm_other_pool_trades'] += 1
            return
        t, seq, buy_base, base, quote = item
        target_is_base, dec = pair
        sol, tokens = (quote, base) if target_is_base else (base, quote)
        # lamports per whole token = nanoSOL per whole token
        price, vol = sol * (10**dec) / tokens, sol/1e9
        if not 0 < price < 1e300: return
        side = 'buy' if buy_base == target_is_base else 'sell'
        self.diag['amm_'+side] += 1
        self.count += 1
        self.last = t if self.last is None else max(t, self.last)
        b = self.bars.get(t)
        if b is None:
            self.bars[t] = [t,price,price,price,price,vol,seq,seq]
            if len(self.bars) > 7200: del self.bars[min(self.bars)]
        else:
            if seq < b[6]: b[2],b[6] = price,seq
            if seq > b[7]: b[1],b[7] = price,seq
            b[3],b[4],b[5] = max(b[3],price),min(b[4],price),b[5]+vol

    def points(self):
        return [self.bars[t][:6] for t in sorted(self.bars)]
