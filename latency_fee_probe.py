"""Read-only public PumpSwap history and two-commitment feed audit. See LATENCY_FEES.md."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from statistics import median
import struct
import time
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from pumpswap import BUY, address, event_data, lookup

SYSTEM = '11111111111111111111111111111111'
COMPUTE = 'ComputeBudget111111111111111111111111111111'
B58 = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
JITO = frozenset("""
96gYZGLnJYVFmbjzopPSU6QiEV5fGqZNyN9nmNhvrZU5
HFqU5x63VTqvQss8hp11i4wVV8bD44PvwucfZ2bU7gRe
Cw8CFyM9FkoMi7K7Crf6HNQqf4uEMzpKw6QNghXLvLkY
ADaUMid9yfUytqMBgopwjb2DTLSokTSzL1zt6iGPaS49
DfXygSm4jCyNCybVYYK6DwvWqjKee8pbDmJGcLWNDXjh
ADuUkR4vqLUMWXxW9gh6D6L8pMSawimctcNZ5pGwDcEt
DttWaMuVvTiduZRnguLF7jNxTgiMBZ1hyAumKUiL2KRL
3AVi9Tg9Uo68tJfuvoKvqKNWKkC5wPdSSdeBnizKZ6jT
""".split())
READ_ONLY = {'getBlockTime', 'getSignaturesForAddress', 'getTransaction'}
LEVELS = ('processed', 'confirmed')
FINAL_TX = {'commitment': 'finalized', 'encoding': 'jsonParsed', 'maxSupportedTransactionVersion': 1}


class RPCError(ValueError):
    pass


def rpc(url, method, params):
    if method not in READ_ONLY:
        raise ValueError('Only the read-only methods of this audit are supported')
    body = json.dumps(dict(jsonrpc='2.0', id=1, method=method, params=params)).encode()
    with urlopen(Request(url, body, {'Content-Type': 'application/json'}), timeout=7) as f:
        data = f.read((4 << 20) + 1)
    if len(data) > 4 << 20:
        raise RPCError('response too large')
    response = json.loads(data)
    if 'error' in response:
        raise RPCError(response['error'].get('code'))
    return response['result']


def unbase58(s):
    if not isinstance(s, str) or len(s) > 128: raise ValueError('invalid base58')
    n = 0
    for ch in s:
        n = n * 58 + B58.index(ch)
    return b'\0' * (len(s) - len(s.lstrip('1'))) + n.to_bytes((n.bit_length() + 7) // 8, 'big')


def stats(values):
    xs = sorted(v for v in values if v is not None)
    if not xs: return {'n': 0}
    return {'n': len(xs), 'min': xs[0], 'p50': median(xs),
            'p90': xs[(9 * len(xs) + 9) // 10 - 1], 'max': xs[-1]}


def utc(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def fee_components(raw):
    """Gross direct pool-side charge; None for unrecorded components, not zero."""
    quote, lp_bps, lp, p_bps, protocol, lp_quote, user_quote = struct.unpack_from('<7Q', raw, 64)
    sign = 1 if raw[:8] == BUY else -1
    creator_bps, creator = struct.unpack_from('<2Q', raw, 344) if len(raw) >= 360 else (None, None)
    if sign == 1 and len(raw) >= 405:
        # Borsh BuyEvent.ix_name follows bool track_volume and 5 eight-byte fields.
        n = struct.unpack_from('<I', raw, 401)[0]
        if n in (18, 21) and raw[405:405+n] in (b'buy_exact_quote_in', b'buy_exact_quote_in_v2'):
            # Exact quote inputs invert these three field roles on chain. Require both identities.
            if creator is None or lp_quote - user_quote != lp or quote - lp_quote != protocol + creator:
                return None
            quote, gross = user_quote, quote - user_quote
            layout = 'buy_exact_quote_in'
        else:
            gross, layout = user_quote - quote, 'standard'
            if lp_quote - quote != lp: return None
    else:
        gross, layout = sign * (user_quote - quote), 'standard'
        if sign * (lp_quote - quote) != lp: return None
    if not quote or gross < lp + protocol:
        return None  # schema and arithmetic do not reconcile; no guessed fees
    residual = None if creator is None else gross - lp - protocol - creator
    return dict(side='buy' if sign == 1 else 'sell', quote=quote, lp=lp, protocol=protocol,
                creator_field=creator, gross=gross, gross_bps=1e4 * gross / quote,
                program_bps=[lp_bps, p_bps, creator_bps], residual=residual, fee_layout=layout)


def nonnegative(x):
    return type(x) is int and x >= 0


def priority(tx, network):
    """Verify legacy/v0 requested CU limit and price or v1 priority against charged total."""
    tr, version = tx['transaction'], tx['version']
    m = tr['message']
    if version == 1:
        cfg = m.get('transactionConfig') or {}
        if 'priorityFee' not in cfg: return None
        p = 0 if cfg['priorityFee'] is None else cfg['priorityFee']
    elif version in ('legacy', 0):
        price = limit = None
        for ix in m['instructions']:
            if ix.get('programId') != COMPUTE: continue
            try: raw = unbase58(ix['data'])
            except (KeyError, ValueError): return None
            if raw[:1] == b'\x02' and len(raw) == 5 and limit is None:
                limit = min(int.from_bytes(raw[1:], 'little'), 1_400_000)
            elif raw[:1] == b'\x03' and len(raw) == 9 and price is None:
                price = int.from_bytes(raw[1:], 'little')
            elif raw[:1] not in (b'\x01', b'\x04') or len(raw) != 5:
                return None
        if price and limit is None: return None  # no feature-set-dependent CU default inference
        p = (price * limit + 999_999) // 1_000_000 if price else 0
    else:
        return None
    n = len(tr['signatures'])
    # Precompile signature charges/unexpected version mean split is not proven here.
    return p if n and nonnegative(p) and network == 5000 * n + p else None


def other_movements(tx):
    """Observable transfers, not assumed total tips/rent or added to reported network fees."""
    meta, m = tx['meta'], tx['transaction']['message']
    inner = meta.get('innerInstructions')
    if not isinstance(inner, list):
        return None, None  # complete same-tx CPI inspection not possible
    tip = funding = 0
    for i in [*m['instructions'], *(i for block in inner for i in block['instructions'])]:
        if i.get('programId') != SYSTEM: continue
        p = i.get('parsed') or {}
        info = p.get('info') or {}
        value = info.get('lamports')
        if not nonnegative(value): continue
        if p.get('type') in ('transfer', 'transferWithSeed') and info.get('destination') in JITO:
            tip += value
        elif p.get('type') in ('createAccount', 'createAccountWithSeed'):
            funding += value
    return tip, funding


def one_transaction(url, pool, signature):
    tx = rpc(url, 'getTransaction', [signature, FINAL_TX])
    if not isinstance(tx, dict): return None
    meta, tr = tx['meta'], tx['transaction']
    if not tr['signatures'] or tr['signatures'][0] != signature or not nonnegative(meta['fee']):
        raise RPCError('transaction identity mismatch')
    match = [r for r in event_data(meta.get('logMessages') or ()) if address(r[120:152]) == pool]
    if meta['err'] is not None or not match:
        # Do not attribute a random or failed signature to a successful swap in this pool.
        return {'signature': signature, 'verified_pool_swap': False, 'failed': meta['err'] is not None}
    tip, funding = other_movements(tx)
    return dict(signature=signature, verified_pool_swap=True, slot=tx['slot'],
                utc_block_time=utc(tx['blockTime']) if nonnegative(tx.get('blockTime')) else None,
                network_fee_lamports=meta['fee'], priority_included_lamports=priority(tx, meta['fee']),
                same_transaction_jito_transfer_lamports=tip, account_funding_lamports=funding,
                venue_fees_per_event_lamports_and_bps=[fee_components(r) for r in match])


def history(url, pool, limit):
    listed = rpc(url, 'getSignaturesForAddress', [pool, {'commitment': 'finalized', 'limit': limit}])
    counts = Counter(listed=len(listed))
    dates, failed, verified, swaps = [], [], [], []
    def fetch(row):
        try:
            return rpc(url, 'getTransaction', [row['signature'], FINAL_TX])
        except (RPCError, OSError, ValueError, KeyError) as e:
            return type(e).__name__

    with ThreadPoolExecutor(max_workers=4) as workers:
        for row, tx in zip(listed, workers.map(fetch, listed)):
            if not isinstance(tx, dict):
                counts['rpc_error_' + tx if isinstance(tx, str) else 'rpc_null'] += 1
                continue
            try:
                meta = tx['meta']
                network = meta['fee']
                if not nonnegative(network) or tx['slot'] != row['slot']:
                    counts['invalid_rpc_transaction'] += 1
                    continue
                if meta['err'] is not None:
                    counts['failed_pool_referencing'] += 1
                    failed.append(network)
                    continue
                rows = [r for r in event_data(meta.get('logMessages') or ()) if address(r[120:152]) == pool]
                if not rows:
                    counts['no_verified_swap_event'] += 1
                    continue
                if nonnegative(tx.get('blockTime')): dates.append(tx['blockTime'])
                counts['verified_transactions'] += 1
                counts['verified_swap_events'] += len(rows)
                record = {'network': network, 'priority': None, 'jito_transfer': None, 'account_funding': None}
                try:
                    record['priority'] = priority(tx, network)
                    record['jito_transfer'], record['account_funding'] = other_movements(tx)
                except (KeyError, TypeError, ValueError):
                    counts['incomplete_transaction_breakdown'] += 1
                verified.append(record)
                for r in rows:
                    fee = fee_components(r)
                    if fee is None:
                        counts['fee_identity_not_verified'] += 1
                    else:
                        swaps.append(fee)
            except (KeyError, TypeError, ValueError):
                counts['invalid_rpc_transaction'] += 1

    def amounts(records, keys):
        return {k: stats(r[k] for r in records) for k in keys}

    return {
        'counts': dict(counts),
        'utc_first_last': [utc(min(dates)), utc(max(dates))] if dates else None,
        'block_time_between_verified_transactions_s': stats(b - a for a, b in zip(sorted(dates), sorted(dates)[1:])),
        'network_and_separate_transfers_lamports': amounts(verified, ('network', 'priority', 'jito_transfer', 'account_funding')),
        'failed_pool_referencing_network_lamports': stats(failed),
        'tx_with_observed_jito_transfer': sum((r['jito_transfer'] or 0) > 0 for r in verified),
        'tx_with_observed_account_funding': sum((r['account_funding'] or 0) > 0 for r in verified),
        'venue_fees_per_event_lamports_and_bps': {
            side: amounts([r for r in swaps if r['side'] == side],
                          ('quote', 'lp', 'protocol', 'creator_field', 'gross', 'residual', 'gross_bps'))
            for side in ('buy', 'sell')
        },
        'program_bps_tiers_lp_protocol_creator_counts': dict(Counter(
            ','.join(map(str, r['program_bps'])) for r in swaps)),
    }


def live_summary(records, block_times):
    ordered = sorted(e['confirmed'][0] for e in records.values() if 'confirmed' in e)
    return {
        'matched_confirmed_minus_processed_s': stats(
            e['confirmed'][0] - e['processed'][0] for e in records.values() if all(k in e for k in LEVELS)),
        'confirmed_trade_notification_intervals_s': stats(b - a for a, b in zip(ordered, ordered[1:])),
        'only_one_level': {k: sum(k in e and len(e) == 1 for e in records.values()) for k in LEVELS},
        'block_time_slots_fetched': sum(t is not None for t in block_times.values()),
        'block_time_slots_attempted': len(block_times),
        'estimate_local_wall_clock_minus_block_time_s': {
            k: stats(e[k][1] - block_times[slot] for (_, slot), e in records.items()
                     if k in e and block_times.get(slot) is not None)
            for k in LEVELS
        },
    }


async def live(endpoint, url, pool, seconds):
    from websockets.asyncio.client import connect
    t0 = time.time()
    records, counts, channels, failure = {}, Counter(), {}, None
    try:
        async with connect(endpoint, open_timeout=10, close_timeout=4, max_size=2 << 20) as ws:
            for i, label in enumerate(LEVELS):
                req = dict(jsonrpc='2.0', id=i, method='logsSubscribe',
                           params=[{'mentions': [pool]}, {'commitment': label}])
                await ws.send(json.dumps(req))
            end = time.monotonic() + seconds
            while (remaining := end - time.monotonic()) > 0:
                try:
                    frame = await asyncio.wait_for(ws.recv(), remaining)
                except TimeoutError:
                    break
                m, wall = time.monotonic(), time.time()
                try:
                    d = json.loads(frame)
                    if 'id' in d:
                        if not nonnegative(d.get('result')) or d['id'] not in (0, 1):
                            counts['ws_subscription_error'] += 1
                        else:
                            label = LEVELS[d['id']]
                            channels[d['result']] = label
                            counts[label + '_ack'] += 1
                        continue
                    p = d['params']
                    label = channels[p['subscription']]
                    result = p['result']
                    slot, v = result['context']['slot'], result['value']
                    sig = v['signature']
                    if not nonnegative(slot) or not isinstance(sig, str) or not sig:
                        raise ValueError('missing slot/signature')
                    counts[label + '_notices'] += 1
                    if v['err'] is not None:
                        counts[label + '_failed'] += 1
                        continue
                    logs = v.get('logs')
                    if not isinstance(logs, list) or not all(isinstance(s, str) for s in logs):
                        raise ValueError('missing log lines')
                    if not any(address(r[120:152]) == pool for r in event_data(logs)):
                        counts[label + '_no_verified_swap_event'] += 1
                        continue
                    seen = records.setdefault((sig, slot), {})
                    if label in seen:
                        counts[label + '_duplicate'] += 1
                        continue
                    seen[label] = (m, wall)
                    counts[label + '_verified'] += 1
                except (ValueError, KeyError, TypeError, IndexError):
                    counts['ws_malformed_message'] += 1
    except Exception as e:
        failure = type(e).__name__  # do not log URL/API key from an exception
    t1 = time.time()
    slots = sorted({slot for (_, slot), e in records.items() if 'confirmed' in e})
    if len(slots) > 24:
        slots = [slots[i * (len(slots) - 1) // 23] for i in range(24)]
    sem = asyncio.Semaphore(4)

    async def get_time(slot):
        async with sem:
            try: t = await asyncio.to_thread(rpc, url, 'getBlockTime', [slot])
            except (OSError, ValueError, KeyError): t = None
            return slot, t if nonnegative(t) else None

    block_times = dict(await asyncio.gather(*(get_time(s) for s in slots)))
    return dict(utc_first_last=[utc(t0), utc(t1)], wall_window_s=t1 - t0,
                ws_terminated_with=failure, counts=dict(counts), **live_summary(records, block_times))


def price_example(h, dollars, sol_usd):
    buy, sell = (h['venue_fees_per_event_lamports_and_bps'][k]['gross_bps'] for k in ('buy', 'sell'))
    tx = h['network_and_separate_transfers_lamports']['network']
    if not all(r['n'] for r in (buy, sell, tx)): return None
    venue = dollars * (buy['p50'] + sell['p50']) / 1e4
    net = 2 * tx['p50'] / 1e9 * sol_usd
    return dict(usd_per_side=dollars, assumed_sol_usd=sol_usd, venue_usd_at_medians=venue,
                network_usd_using_median_twice=net, fees_only_total_usd=venue + net,
                fees_only_percent_of_buy_notional=100 * (venue + net) / dollars)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mint', required=True)
    p.add_argument('--pool', required=True)
    p.add_argument('--history', type=int, default=64)
    p.add_argument('--signature', help='optional exact finalized transaction to verify against this pool')
    p.add_argument('--live', type=int, default=0, metavar='SECONDS')
    p.add_argument('--rpc', default=os.getenv('SOLANA_HTTP') or 'https://solana-rpc.publicnode.com')
    p.add_argument('--ws', default=os.getenv('SOLANA_WS') or 'wss://api.mainnet-beta.solana.com')
    p.add_argument('--sol-usd', type=float, help='optional explicit conversion assumption, not live price')
    p.add_argument('--notional-usd', type=float, default=2.0)
    a = p.parse_args(argv)
    if not (0 <= a.history <= 200 and 0 <= a.live <= 900 and (a.history or a.live or a.signature)):
        p.error('Choose history 0–200 and live 0–900 seconds; enable one or provide --signature')
    try:
        if any(len(unbase58(s)) != 32 for s in (a.mint, a.pool)):
            raise ValueError
        if a.signature is not None and len(unbase58(a.signature)) != 64:
            p.error('Expected a base58 transaction signature')
    except ValueError:
        p.error('Expected a mint and a pool address, both base58 public keys')
    if any(not (math.isfinite(x) and x > 0) for x in (a.notional_usd, a.sol_usd) if x is not None):
        p.error('USD amounts must be finite and positive')
    if urlsplit(a.rpc).scheme not in ('http', 'https') or urlsplit(a.ws).scheme not in ('ws', 'wss'):
        p.error('Invalid RPC or WebSocket scheme')
    try:
        pair = lookup(a.rpc, a.pool, a.mint, 0)
    except (OSError, ValueError, KeyError) as e:
        p.exit(2, 'Could not verify the pool and mint: ' + type(e).__name__ + '\n')
    if pair is None or pair[0] is not True:
        p.exit(2, 'Expected a PumpSwap pool with this mint as the base and WSOL as the quote\n')
    report = dict(mint=a.mint, pool=a.pool, token_decimals=pair[1], observed_utc=utc(time.time()),
                  rpc_host=urlsplit(a.rpc).hostname, ws_host=urlsplit(a.ws).hostname,
                  limits=['No orders sent; submission-to-fill latency and unlanded attempts are not measured.',
                          'blockTime is an estimated whole second; local UTC may be skewed.',
                          'Historical adjacent prints are not executable quotes at an arbitrary time.',
                          'Priority is part of the network fee, not an extra cost.',
                          'No unobserved tips, refundable deposit, slippage/price impact, or UI surcharge inferred.'])
    if a.live: report['live'] = asyncio.run(live(a.ws, a.rpc, a.pool, a.live))
    if a.signature:
        try: report['signature_check'] = one_transaction(a.rpc, a.pool, a.signature)
        except (OSError, ValueError, KeyError, TypeError) as e:
            report['signature_error'] = type(e).__name__
    if a.history:
        try:
            report['history'] = history(a.rpc, a.pool, a.history)
        except (OSError, ValueError, KeyError) as e:
            report['history_error'] = type(e).__name__
        if a.sol_usd is not None and 'history' in report:
            report['illustrative_fee_only_round_trip'] = price_example(report['history'], a.notional_usd, a.sol_usd)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int('history_error' in report or ('signature_error' in report)
               or (a.signature and not (report.get('signature_check') or {}).get('verified_pool_swap'))
               or (a.live and not all(
        report['live']['counts'].get(k + '_ack') for k in LEVELS)))


if __name__ == '__main__':
    raise SystemExit(main())
