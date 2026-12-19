"""Role-free archive clock proxy, not a simulator of actual Solana inclusion."""
from argparse import ArgumentParser
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median, mean
from zipfile import ZipFile

from research.h03_barrier import pilot as h03
from research.sequence_retrain import data

HERE = Path(__file__).resolve().parent
PROTO = HERE / 'protocol.json'
X = h03.X
P = h03.P
SCENARIOS = ((0, 0), (0, 1), (0, 2), (1, 0), (2, 0), (1, 1), (2, 2))
LOTS = (.75, 37.5)
BANK = 1000.
PATHS = 128

def prefix(tape, times, decision, extra_s):
    # Delaying publications also changes which of the fixed trailing seconds
    # are usable, rather than redefining the clock of the decision.
    lo = bisect_left(times, decision-15)
    hi = bisect_left(times, decision-extra_s)
    prev = tape[lo:hi]
    if not prev or not h03.ordered_keys(prev):
        return None
    x = prev[-1][4]
    signed = sum((1 if r[2] else -1)*r[3] for r in prev)
    return x, len(prev), signed > 0 and len(prev) >= 8

def observed_pick(tape, times, start, end, extra_slots):
    a, b = bisect_left(times, start), bisect_right(times, end)
    rows = tape[a:b]
    if not rows:
        return None, 'no_archive_event'
    if not h03.ordered_keys(rows):
        return None, 'ambiguous_archive_order'
    skip, previous = -1, None
    for i, row in enumerate(rows, a):
        if row[6] != previous:
            skip += 1
            previous = row[6]
        if skip == extra_slots:
            return i, None
    return None, 'no_distinct_observed_slot_in_window'

def sell_path(tape, times, i, lot, slots):
    b = tape[i]
    principal, qty = h03.position(b[4], b[4]/b[5], lot)
    start = b[0]+X['hold_s']+X['exit_lag_s']
    j, why = observed_pick(tape, times, start, start+X['exit_grace_s'], slots)
    k = b[4]**2/b[5]
    delta = h03.continuous_x(qty, k, h03.target(lot, 'base')) - (b[4]+principal)
    if j is None:
        return ('unknown_exit', why, b[0], None, None, delta)
    z = tape[j]
    # End-window checks do not certify every intervening event. Fail closed
    # if encountered chain ordering itself is contradictory.
    if not h03.ordered_keys(tape[i:j+1]):
        return ('unknown_exit', 'ambiguous_intervening_order', b[0], None, None, delta)
    gross = h03.sale(z[4]+principal, z[4]**2/z[5], qty)
    net = max(0., X['sol_usd']*(gross*(1-X['venue_fee'])*(1-X['slippage_each_side'])-X['network_fee_sol']))-lot
    return ('priced', None, b[0], z[0], net, delta)

def outcome(tape, times, stamp, lot, slots):
    start = stamp+X['entry_lag_s']
    i, why = observed_pick(tape, times, start, start+X['entry_grace_s'], slots)
    if i is None:
        return ('no_entry', why, None, None, None, None)
    return sell_path(tape, times, i, lot, slots)

def stratum(stamp, p):
    depth, count, _ = p
    return (stamp, 0 if depth<40 else 1 if depth<70 else 2, 0 if count<8 else 1 if count<16 else 2)

def random_paths(rows, lot, prefix_s, slots, n=PATHS):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        p = row['p'][prefix_s]
        if p is not None and depth_ok(p, lot):
            groups[stratum(row['t'], p)].append(i)
    active = {i for ids in groups.values() for i in ids if rows[i]['p'][prefix_s][2]}
    counts = [sum(i in active for i in ids) for ids in groups.values()]
    eligible_group_count = sum(k>0 for k in counts)
    alternative_support = sum(k for k, ids in zip(counts, groups.values()) if 0<k<len(ids))
    paths = []
    rng = Random(400071)
    for _ in range(n):
        draws = (i for k, ids in zip(counts, groups.values()) for i in rng.sample(ids, k))
        paths.append(account(rows, draws, lot, slots))
    return active, paths, eligible_group_count, alternative_support

def depth_ok(p, lot):
    return p[0]*X['sol_usd']*P['depth_fraction'] >= lot

def account(rows, indices, lot, slots):
    cash, peak, locked, losses, done = BANK, BANK, 0., 0, -1
    result = Counter()
    for i in sorted(indices):
        r = rows[i]
        if locked or losses >= P['consecutive_loss_stop'] or r['t'] <= done:
            result['policy_skip'] += 1
            continue
        if lot > min(cash*P['cash_fraction'],cash-peak*(1-P['max_start_drawdown'])):
            result['capital_skip'] += 1
            continue
        status, _, entry, exit_, pnl, _ = r['o'][lot, slots]
        result[status] += 1
        if status == 'no_entry':
            done=r['t']+X['entry_lag_s']+X['entry_grace_s']
        elif status == 'unknown_exit':
            cash-=lot
            locked=lot
        else:
            cash+=pnl
            peak=max(cash,peak)
            losses = losses+1 if pnl < 0 else 0
            done=exit_
    return {'free_usd': cash, 'locked_usd': locked, **result}

def paired(rows, lot, prefix_s, slots):
    common = [r for r in rows if r['p'][0] and r['p'][prefix_s]
              and r['p'][0][2] and r['p'][prefix_s][2]
              and depth_ok(r['p'][0], lot) and depth_ok(r['p'][prefix_s], lot)]
    pairs = [(r['o'][lot,0][4],r['o'][lot,slots][4]) for r in common
             if r['o'][lot,0][0]=='priced' and r['o'][lot,slots][0]=='priced']
    mark_deltas = [r['m'][lot,slots] for r in common if r['m'][lot,slots] is not None]
    return dict(common_signal_count=len(common), paired_prices=len(pairs),
                paired_pnl_usd_change=mean([b-a for a,b in pairs]) if pairs else None,
                paired_fixed_entry_mark_count=len(mark_deltas),
                paired_fixed_entry_mark_change_usd=mean(mark_deltas) if mark_deltas else None)

def read_rows(archive):
    if data.sha(archive) != CFG['sha256']:
        raise ValueError('archive hash mismatch')
    with ZipFile(archive) as z:
        _, tapes, source=data.read_member(z,'pump')
    end=max(tape[-1][0] for tape in tapes.values())
    rows, cut = [], 0
    for mint, tape in tapes.items():
        times=tuple(x[0] for x in tape)
        decision=times[0]+15
        if decision+30>end:
            cut += 1
            continue
        p={d:prefix(tape,times,decision,d) for d in (0,1,2)}
        o={(lot,s):outcome(tape,times,decision,lot,s) for lot in LOTS for s in (0,1,2)}
        m={}
        for lot in LOTS:
            base=o[lot,0]
            entry_index,_=observed_pick(tape,times,decision+X['entry_lag_s'],
                                        decision+X['entry_lag_s']+X['entry_grace_s'],0)
            for s in (0,1,2):
                out=sell_path(tape,times,entry_index,lot,s) if base[0]=='priced' else None
                m[lot,s]=out[4]-base[4] if out and out[0]=='priced' else None
        rows.append(dict(t=decision,key=sha256(mint.encode()).digest(),p=p,o=o,m=m))
    rows.sort(key=lambda r:(r['t'],r['key']))
    return rows,dict(source),cut

def summarize(rows, lot, prefix_s, slots):
    active, rand, strata, alternative = random_paths(rows,lot,prefix_s,slots)
    observed = [r['o'][lot,slots] for i,r in enumerate(rows) if i in active]
    statuses=Counter(o[0] for o in observed)
    prices=[o[4] for o in observed if o[0]=='priced']
    deltas=[o[5] for o in observed if o[5] is not None]
    result=account(rows,active,lot,slots)
    random_cash=[v['free_usd'] for v in rand]
    return {
        'candidate_prefixes':sum(r['p'][prefix_s] is not None for r in rows),
        'prefix_signals_before_size_gate':sum(r['p'][prefix_s] is not None and
            r['p'][prefix_s][2] for r in rows),
        'signal_count':len(active), 'match_strata':strata, 'signal_with_alternative_in_stratum':alternative,
        'statuses_without_account_contention':dict(statuses),
        'mean_priced_pnl_usd':mean(prices) if prices else None,
        'median_required_external_virtual_delta_sol':median(deltas) if deltas else None,
        'account':result, 'wait':BANK, 'matched_random_cash_median':median(random_cash),
        'account_minus_mean_matched_random_cash':result['free_usd']-mean(random_cash),
        'account_minus_WAIT_cash':result['free_usd']-BANK,
        **paired(rows,lot,prefix_s,slots),
    }

CFG=json.loads(PROTO.read_text())

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    rows, counts, cutoff = read_rows(args.archive)
    result={'protocol_sha256':data.sha(PROTO),'counts':counts,'administrative_tail_mints':cutoff,
            'rows':len(rows),'max_observed_prefix_virtual_sol':max(r['p'][0][0] for r in rows if r['p'][0]),
            'day':datetime.fromtimestamp(rows[0]['t'],timezone.utc).date().isoformat(),
            'clock_scope':'event-second and observed chain order only; NO receive/decoded/proof/real inclusion',
            'lot_size_usd':{str(lot):{f'p{p}s_quote{s}slots':summarize(rows,lot,p,s)
                              for p,s in SCENARIOS} for lot in LOTS}}
    with args.out.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')

if __name__=='__main__':
    main()
