"""Read the pinned July member only; do not silently substitute another clock/dataset."""
from collections import defaultdict
import csv
import gzip
import io
from math import isfinite
from zipfile import ZipFile

from execution_matrix import ARCHIVE_SHA256, verify_source
from study_chordia import CUTOFF, schedule, setup
from research.policy_contract.audit import freeze

HEADER = ('mint', 'ts', 'wallet', 'side', 'amount_sol', 'reserve_sol', 'price_sol')


def load_july(path):
    verify_source(path)
    tapes = defaultdict(list)
    lo, hi, total = None, None, 0
    with ZipFile(path) as z:
        names = [name for name in z.namelist() if name.endswith('/data/july.csv.gz')]
        if len(names) != 1:
            raise ValueError('expected one pinned July member')
        with z.open(names[0]) as blob, gzip.GzipFile(fileobj=blob) as raw:
            source = csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8'))
            if tuple(source.fieldnames or ()) != HEADER:
                raise ValueError('unexpected July schema: cannot certify which clocks are missing')
            for row in source:
                total += 1
                side = row['side']
                if side not in ('buy', 'sell'):
                    raise ValueError('unexpected side')
                t = int(row['ts'])
                volume, reserve, price = (float(row[k]) for k in HEADER[4:])
                if not row['mint'] or not all(isfinite(x) and x > 0 for x in (volume, reserve, price)):
                    continue
                tapes[row['mint']].append((t, row['wallet'], side == 'buy', volume, reserve, price))
                lo = t if lo is None else min(lo, t)
                hi = t if hi is None else max(hi, t)
    if lo is None:
        raise ValueError('no July events')
    for tape in tapes.values():
        tape.sort(key=lambda r:r[0])  # retain source order on ties; not a within-block proof
    _, prior, timed, _ = setup(tapes, lo, hi + 1)
    slots, stats = schedule(timed, 2, 0.0)  # fixed, not selected by this replay
    return freeze(slots), tapes, dict(source_sha256=ARCHIVE_SHA256, source_member=names[0],
        header=list(HEADER), rows=total, valid_rows=sum(map(len, tapes.values())),
        mints=len(tapes), archive_from_s=lo, archive_until_s_exclusive=hi + 1,
        strategy_cutoff_s=CUTOFF, prior_bars=prior, eligible_bars_after_cutoff=sum(map(len, timed.values())),
        **stats)


def demo():
    # Fabricated IDs, decision schedule and seconds. No return here is market evidence.
    slots = [(100, 'SYN_A', ['SYN_B']), (115, 'SYN_A', ['SYN_B']),
             (130, 'SYN_A', ['SYN_B']), (145, 'SYN_A', [])]
    def row(t, price):
        return (t,'synthetic',True,.02,40.,price)
    a = [(97,1e-7),(99,1.05e-7),(102,1e-7),(107,1.3e-7),(114,1.2e-7),
         (117,1.1e-7),(129,0.9e-7),(132,1.05e-7),(137,1.3e-7)]
    b = [(99,1.1e-7),(114,9e-8),(118,9e-8),(123,1.e-7),(128,1.e-7),
         (132,1.1e-7),(137,1.18e-7)]
    tapes = {'SYN_A':[row(*r) for r in a], 'SYN_B':[row(*r) for r in b]}
    return freeze(slots), tapes, dict(rows=len(a)+len(b), mints=2, source_sha256=None)
