"""BR-01: read-only, pinned curve archives. Refuses a mixed or unpinned feed."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import median

AUG_SHA = "af1fd9acb48dc97ea2c9b629c0d023fdc831794433b134e84be9b442c75c30e3"
TX_SHA = "01c6f2ee1e63226a5a14d0a8e65f204ec5706ed33dc53c64be4aa078ca4f70ed"
OCT_SHA = "5ecb0e31a6b1050584594d02e6e5ce339407db4b9c6d9a8e63bbd80b53c8d93e"
PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
LEG = {"66063d1201daebea": True, "38fc74089edfcd5f": True, "33e685a4017f83ad": False}
CPI = "e445a52e51cb9a1d"
OP_RE = re.compile(r"(?:^|[\[ :,])" + PUMP + r":([0-9a-f]{16})(?=[:,\] ]|$)")
TOPIC = "prod.rpc.solana.pumpfun.trade"
COLS = ("block_time ingested_at slot tx_index signature payload_hash mint trade_user ix_name is_buy "
        "sol_amount token_amount virtual_sol_reserves virtual_token_reserves "
        "real_sol_reserves real_token_reserves fee fee_basis_points creator_fee creator_fee_basis_points source_topic").split()


def checked(path, expected):
    with open(path, 'rb') as f:
        h = hashlib.file_digest(f, 'sha256').hexdigest()
    if h != expected:
        raise ValueError(f"{Path(path).name}: unpinned SHA-256 {h}")


def batches(path, columns):
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=columns):
        yield from b.to_pylist()


def side(ix, flag):
    if ix in ('buy','buy_exact_sol_in','buy_exact_quote_in') and flag is True:
        return True
    if ix == 'sell' and flag in (None,False):
        return False
    return None


def witness(trace, is_buy):
    if not trace or is_buy is None:
        return False
    ops = OP_RE.findall(trace)
    # Reject truncated / unparsed Pump calls (don't ignore a contradictory program).
    if len(ops) != trace.count(PUMP + ':') or ops.count(CPI) != 1:
        return False
    calls = [op for op in ops if op != CPI]
    return len(calls) == 1 and calls[0] in LEG and LEG[calls[0]] == is_buy


@dataclass(frozen=True, slots=True)
class Event:
    b: int; a: int; slot: int; ix: int|None; sig: str; ident: bytes; mint: str; who: str
    buy: bool|None; ds: int|None; dt: int|None; vs: int|None; vt: int|None
    rs: int|None; rt: int|None; fee: int|None; cfee: int|None; fb: int|None; cb: int|None
    topic: str = TOPIC

    def valid(self):
        return (self.topic == TOPIC and self.buy is not None and self.who and self.sig
                and all(x is not None and x > 0 for x in (self.ds,self.dt,self.vs,self.vt))
                and all(x is not None and x >= 0 for x in (self.rs,self.rt,self.fb,self.cb))
                and 0 <= self.fb + self.cb < 10000
                and (self.fee is not None and self.fee >= 0 or self.fb == 0 and self.fee is None)
                and (self.cfee is not None and self.cfee >= 0 or self.cb == 0 and self.cfee is None))


def ordered_visible(events, clock):
    """Only records that actually arrived. Ties affecting the state => no quote/bar."""
    rows = [r for r in events if r.a <= clock]
    if not rows:
        return []
    if not all(r.valid() for r in rows):
        return None
    if len(rows) > 1 and (any(r.ix is None for r in rows) or
            len({(r.slot, r.ix) for r in rows}) != len(rows)):
        return None
    return sorted(rows, key=lambda x:(x.slot, x.ix or 0))


def raw_aug(trades, txmeta):
    checked(trades,AUG_SHA); checked(txmeta,TX_SHA)
    stats=Counter()
    rows=[]; by_sig=Counter(); seen=set(); lags=[]; kinds=Counter(); fee_pairs=Counter()
    for r in batches(trades,COLS):
        stats['raw']+=1
        if not (r['signature'] and r['payload_hash'] and r['mint'] and r['block_time']):
            raise ValueError('incomplete event identity')
        ident=(r['signature'],r['payload_hash'])
        if ident in seen:
            stats['exact_duplicates']+=1
            continue
        seen.add(ident); by_sig[r['signature']]+=1
        b=int(r['block_time'].timestamp())
        a=r['ingested_at']; lag=a.timestamp()-b if a else None
        if lag is not None:
            lags.append(lag)
        e=Event(b,max(b+2, math.ceil(a.timestamp())) if a else 10**16,r['slot'],r['tx_index'],
                r['signature'],r['payload_hash'],r['mint'],r['trade_user'],side(r['ix_name'],r['is_buy']),
                r['sol_amount'],r['token_amount'],r['virtual_sol_reserves'],r['virtual_token_reserves'],
                r['real_sol_reserves'],r['real_token_reserves'],r['fee'],r['creator_fee'],
                r['fee_basis_points'],r['creator_fee_basis_points'],r['source_topic'])
        rows.append(e); kinds[r['ix_name']]+=1; fee_pairs[(e.fb,e.cb)]+=1
    traces={}; tx_seen=set(); duplicates=set()
    for tx in batches(txmeta,['signature','slot','tx_index','ix_iix','block_time']):
        sig=tx['signature']; stats['txmeta_rows']+=1
        if sig in tx_seen: duplicates.add(sig)
        tx_seen.add(sig)
        if sig in by_sig and tx['tx_index'] is not None and tx['block_time'] and tx['ix_iix']:
            traces[sig]=(tx['slot'],tx['tx_index'],math.ceil(tx['block_time'].timestamp()),tx['ix_iix'])
    proof={}; table=defaultdict(lambda:defaultdict(list)); rates=Counter(); dqs=Counter()
    for e in rows:
        table[e.mint][e.b].append(e)
        x=traces.get(e.sig)
        if (e.topic==TOPIC and by_sig[e.sig]==1 and e.sig not in duplicates and
                x and (e.slot,e.ix)==x[:2] and witness(x[3],e.buy)):
            stamp=(max(e.a,x[2]),e.b)
            if e.mint not in proof or stamp<proof[e.mint]:
                proof[e.mint]=stamp
            stats['legacy_witness_rows']+=1
        if e.valid():
            for basis,amt in ((e.fb,e.fee),(e.cb,e.cfee)):
                if basis>0:
                    # ±1 lamport: provider raw fields vs rate applied to actual trade.
                    rates['observed_nonzero_rate_checks']+=1
                    rates['within_one_lamport']+=int(abs((amt or 0) - (e.ds*basis+9999)//10000)<=1)
    for mint, secs in table.items():
        prev=None
        for b, es in sorted(secs.items()):
            ordered=ordered_visible(es,10**18)
            if ordered is None:
                dqs['invalid_or_ambiguous_mint_seconds']+=1
                prev=None; continue
            for e in ordered:
                # Empirical post-event reserve direction/size, no price/return optimization.
                if prev and 0<=b-prev.b<=2:
                    sign=1 if e.buy else -1
                    dqs['adjacent_checks']+=1
                    dqs['both_virtual_deltas_match_raw_amounts']+=int(
                        e.vs-prev.vs==sign*e.ds and e.vt-prev.vt==-sign*e.dt)
                prev=e
    import numpy as np
    stats.update(dqs); stats.update(rates)
    qa={**stats,'mints':len(table),'mints_with_legacy_witness':len(proof),
        'instruction_labels':dict(kinds),'observed_fee_bps_pairs':{str(k):v for k,v in sorted(fee_pairs.items())},
        'ingest_lag_s_p50_p95_p99_max':np.percentile(lags,[50,95,99,100]).round(6).tolist(),
        'received_later_than_frozen_2s':sum(x>2 for x in lags),
        'utc_epoch_range':[min(r.b for r in rows),max(r.b for r in rows)],
        'unique_block_minutes':len({r.b//60 for r in rows})}
    return table,proof,qa


def october_qa(path):
    checked(path,OCT_SHA)
    types=Counter(); kinds=Counter(); seen=set(); last=None; late=0; invalid=0; collisions=0
    slots=defaultdict(set); gaps=[]; lags=[]
    with gzip.open(path,'rt') as f:
        for line in f:
            r=json.loads(line); kind=r['type']; types[kind]+=1
            if kind=='gap':
                gaps.append({k:v for k,v in r.items() if k in ('t','gapMs','gap_ms','ms','gap')})
            if kind!='trade': continue
            key=(r.get('sig'),r.get('i'))
            collisions+=key in seen; seen.add(key)
            curr=r.get('t'); late+=last is not None and curr < last if curr is not None else 0
            if curr is not None: last=curr
            if curr is not None and r.get('bt') is not None: lags.append(curr/1000-r['bt'])
            slots[(r.get('slot'),r.get('mint'))].add(r.get('sig'))
            if 'quote' in r: kinds['explicit_other_quote']+=1; continue
            if not all(r.get(k) is not None for k in ('sol','tokens','vs','vt','fee','cfee','side')):
                invalid+=1; continue
            kinds['native_schema']+=1
    import numpy as np
    return {'types':dict(types),'native_currency':dict(kinds),'invalid_native_shape':invalid,
        'duplicate_sig_i':collisions,'receive_clock_reversals':late,'gap_markers':gaps,
        'mint_slots_multiple_transactions_no_cross_tx_i':sum(len(v)>1 for v in slots.values()),
        'receipt_minus_block_s_p50_p95_p99':np.percentile(lags,[50,95,99]).round(4).tolist(),
        'purpose':'schema/capture quality only, no economic test'}
