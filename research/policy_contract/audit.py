"""Audit one Chordia matched tape on the original one-position accounts (research only).

A matched decision clock exists independently of either account's ability to fund
it. This CLI compares one reproducible random *path*; it is not an estimate of
the mean random portfolio. See study_chordia.py for the full Monte Carlo.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from study_chordia import (FILES, SEED, TAIL, delta_interval, execution,
                           ledger, np, read_book, schedule, setup, verify_source)


@dataclass(frozen=True)
class Slot:
    clock: int
    candidate: str
    alternatives: tuple
    # None = unmatched, excluded symmetrically and counted, never filled later.
    control: str | None


def freeze(slots, seed=SEED):
    """No tape/label/account argument: commit matches before pricing outcomes."""
    rng = np.random.default_rng(seed)
    plan = []
    for t, candidate, alternatives in slots:
        if type(t) is not int or (plan and t < plan[-1].clock + TAIL):
            raise ValueError('unordered or overlapping execution clocks')
        if not isinstance(candidate, str) or not candidate:
            raise ValueError('missing candidate mint')
        pool = tuple(alternatives)
        if any(not isinstance(m, str) or not m for m in pool):
            raise ValueError('missing alternative mint')
        if len(set(pool)) != len(pool) or candidate in pool:
            raise ValueError('duplicated mint or self match')
        pool = tuple(sorted(pool))
        picked = pool[int(rng.integers(len(pool)))] if pool else None
        plan.append(Slot(t, candidate, pool, picked))
    return tuple(plan)


def audit(plan, quote, include_rows=False):
    """quote(clock, mint) must be the same frozen execution engine for both sides.

    Outcomes for blocked clocks exist only as independent diagnostics, not
    account fills. An unresolved exit is not assigned a realized sale.
    """
    pairs = [s for s in plan if s.control is not None]
    digest = hashlib.sha256(json.dumps(
        [(s.clock, s.candidate, s.alternatives, s.control) for s in plan],
        ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()
    candidate = []
    control = []
    all_controls = []
    for s in pairs:
        candidate.append((s.clock, *quote(s.clock, s.candidate)))
        alternatives = {m: (s.clock, *quote(s.clock, m)) for m in s.alternatives}
        control.append(alternatives[s.control])
        all_controls.append(list(alternatives.values()))
    accts = []
    fates = []
    for trades in (candidate, control):
        account = ledger(trades, capture_fates=True)
        fates.append(account.pop('slot_fates'))
        account.pop('series')
        accts.append(account)
    rows = []
    overlap = dict.fromkeys(('both', 'candidate_only', 'control_only', 'neither'), 0)
    first = None
    blocked = {'blocked_unresolved', 'blocked_budget'}
    for s, (tc, c), (tr, r) in zip(pairs, *fates, strict=True):
        if tc != s.clock or tr != s.clock:
            raise ValueError('ledger returned a different decision clock')
        ce, re = c not in blocked, r not in blocked
        mask = ('both' if re else 'candidate_only') if ce else ('control_only' if re else 'neither')
        overlap[mask] += 1
        row = dict(clock=s.clock, candidate_mint=s.candidate, control_mint=s.control,
                   candidate_fate=c, control_fate=r)
        if first is None and ce != re:
            first = row
        if include_rows:
            rows.append(row)
    result = dict(
        scope='strict matched Chordia schedule; one frozen random portfolio draw, not its mean',
        schedule_sha256=digest, scheduled=len(plan), unmatched=len(plan)-len(pairs),
        matched_clocks=len(pairs), funded_overlap=overlap, first_asymmetric_clock=first,
        candidate_account=accts[0], control_account=accts[1],
        # This statistic includes every matched clock even after an account is blocked.
        # It is a stress valuation, not cash profit. No confidence interval for one block.
        paired_opportunity_stress_vs_uniform_control=delta_interval(candidate, all_controls))
    if include_rows:
        result['matched_rows'] = rows
    return result


def july(path, include_rows=False):
    verify_source(path)
    lo, hi, _, tapes = read_book(path)[FILES[0]]
    _, _, timed, _ = setup(tapes, lo, hi)
    slots, _ = schedule(timed, 2, 0.)  # published primary: positive OIBVOL
    plan = freeze(slots)
    return audit(plan, lambda t, mint: execution(tapes[mint], t, 'strict'), include_rows)


def demo(include_rows=False):
    # The +$1 counterfactual cannot credit the locked account.
    plan = freeze([(0, 'A', ['B']), (15, 'C', ['D']), (30, 'E', [])])
    outcomes = {'A': ('unknown_exit', None), 'B': ('no_entry', None),
                'C': ('priced', 1.), 'D': ('priced', -.10)}
    return audit(plan, lambda t, mint: outcomes[mint], include_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo', action='store_true', help='deterministic counterexample; not market data')
    source.add_argument('--july-archive', type=Path, help='pinned July archive, checksum verified')
    parser.add_argument('--rows', action='store_true', help='include both per-account fates at each matched clock')
    args = parser.parse_args()
    out = july(args.july_archive, args.rows) if args.july_archive else demo(args.rows)
    out['input'] = 'pinned July archive; previously examined' if args.july_archive else 'synthetic counterexample'
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
