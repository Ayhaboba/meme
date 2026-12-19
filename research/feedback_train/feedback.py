#!/usr/bin/env python3
"""Offline, selected-outcome research only. Never load these candidates in the bot."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np

NS = 10**9
FORM = 'meme-paper-feedback-candidates-v1'
EVENTS = {'SIGNAL', 'BUY', 'EXIT_REQUEST', 'HOLD', 'CANCEL', 'SELL', 'UNKNOWN'}
MAX_LINE_BYTES = 16 * 1024**2


class Invalid(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise Invalid(message)


def finite(x):
    return type(x) in (int, float) and isfinite(x)


def encoded(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(obj):
    return hashlib.sha256(encoded(obj).encode()).hexdigest()


def unique_fields(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, 'duplicate JSON key')
        out[key] = value
    return out


def strict_json(raw):
    def invalid_constant(_):
        raise Invalid('invalid non-finite JSON value')
    return json.loads(raw, object_pairs_hook=unique_fields, parse_constant=invalid_constant)


def rows(path):
    """Stream one journal. Reject torn or overlong writes instead of bridging them."""
    with Path(path).open('rb') as f:
        while line := f.readline(MAX_LINE_BYTES + 1):
            require(len(line) <= MAX_LINE_BYTES and line.endswith(b'\n'), 'truncated/oversized journal row')
            row = strict_json(line)
            require(isinstance(row, dict), 'journal line must be object')
            yield row


@dataclass(frozen=True)
class Example:
    decision_ns: int
    label_ns: int
    x: tuple
    pnl: float | None
    available: bool
    scope: str
    decision_id: str


def account_capital(config, account, profile):
    """Schema 1 UI config.capital describes the displayed profile, not necessarily this one."""
    displayed, display_capital = config.get('profile'), config.get('capital')
    if (type(displayed) is not int or displayed not in (20, 100) or not finite(display_capital)
            or not 1 <= display_capital <= 10_000 or abs(display_capital-round(display_capital,2)) > 1e-7):
        return None  # no inference for legacy journals without identifiable capital metadata
    summary = account.get('summary')
    execution = summary.get('execution') if isinstance(summary, dict) else None
    if not isinstance(execution, dict):
        return None
    cash, locked, net = execution.get('free_cash'), execution.get('locked_cost_basis'), summary.get('net')
    if not all(map(finite, (cash,locked,net))) or cash < -1e-8 or locked < -1e-8:
        return None
    raw = cash + locked - net  # Agent.summary defines net = cash + locked - starting capital.
    if not isfinite(raw):
        return None
    capital = round(raw,2)
    if not 1 <= capital <= 10_000 or abs(raw-capital) > 1e-7:
        return None
    if displayed == int(profile) and abs(capital-display_capital) > 1e-7:
        return None
    return capital


def collect(paths, profile, horizon_seconds):
    """Pair only lifecycle events of the existing schema, never impute a missing reward."""
    counts = Counter()
    examples, intervals, sessions = [], [], set()
    expected_names = None
    max_horizon = horizon_seconds * NS
    for path in paths:
        stream = rows(path)
        head = next(stream, {})
        names = head.get('feature_names')
        sid, mint, created = (head.get(k) for k in ('session_id', 'mint', 'created_ns'))
        require(head.get('type') == 'session' and type(head.get('schema')) is int and head['schema'] == 1,
                'expected decision journal schema 1')
        require(isinstance(sid, str) and sid and sid not in sessions and isinstance(mint, str) and mint,
                'session identity missing or repeated')
        sessions.add(sid)
        require(isinstance(names, list) and 1 <= len(names) <= 1024 and all(isinstance(s, str) and s for s in names)
                and len(set(names)) == len(names), 'invalid feature schema')
        require(expected_names is None or expected_names == names, 'feature order changed')
        expected_names = names
        weight_map = head.get('weights_sha256')
        base = weight_map.get(profile) if isinstance(weight_map, dict) else None
        require(isinstance(base, dict) and {'multi', 'entry', 'exit'} <= base.keys()
                and all(isinstance(v, str) and len(v) == 64 and all(c in '0123456789abcdef' for c in v)
                        for v in base.values()), 'base weights SHA-256 missing')
        require(type(created) is int and created > 0, 'missing session clock')
        prev_t = None
        prev_ns = created
        pending = None
        had_tick = False
        for row in stream:
            t, stamp = row.get('t'), row.get('recorded_ns')
            require(row.get('type') == 'tick' and type(t) is int and type(stamp) is int
                    and stamp > prev_ns and stamp >= (t + 1) * NS
                    and (prev_t is None or t > prev_t), 'regressing clock or unclosed tick')
            config, profiles = row.get('config'), row.get('profiles')
            p = profiles.get(profile) if isinstance(profiles, dict) else None
            require(isinstance(config, dict) and isinstance(p, dict) and isinstance(p.get('events'), list)
                    and isinstance(row.get('status'), str), 'missing tick/profiles/config')
            # Pause and selected display profile do not change positions already executing; all other settings do.
            policy = {k: v for k, v in config.items() if k not in ('profile', 'paused', 'capital')}
            capital = account_capital(config, p, profile)
            if capital is None:
                counts['ticks_without_verified_profile_capital'] += 1
            hold, delay = policy.get('hold'), policy.get('delay')
            bounded = (type(hold) is int and type(delay) is int and hold > 0 and delay > 0
                       and hold + delay + 1 <= horizon_seconds)
            scope = digest({'feature_names': names, 'weights_sha256': base, 'profile': profile,
                            'starting_capital_usd': capital, 'policy': policy})
            discontinuity = (prev_t is not None and t != prev_t + 1) or row['status'] != 'На связи'
            if discontinuity:
                counts['ticks_with_discontinuity'] += 1
            if pending is not None and (discontinuity or capital is None or scope != pending['scope']):
                pending['tainted'] = True
            prev_t, prev_ns, had_tick = t, stamp, True
            counts['ticks'] += 1
            if (p.get('action') == 'WAIT' and not p['events'] and isinstance(p.get('selected'), dict)
                    and p['selected'].get('t') == t and p['selected'].get('mint') == mint):
                counts['wait_ticks_unlabelled'] += 1
            for ev in p['events']:
                require(isinstance(ev, list) and len(ev) == 4 and type(ev[0]) is int and ev[0] == t
                        and isinstance(ev[1], str) and ev[1] in EVENTS and ev[2] == mint and finite(ev[3]),
                        'invalid/cross-mint lifecycle event')
                kind = ev[1]
                if kind == 'SIGNAL':
                    # No duplicate/replacement of the currently tracked position.
                    require(pending is None, 'overlapping or duplicate SIGNAL')
                    x, pick = p.get('features'), p.get('selected')
                    valid = (isinstance(x, list) and len(x) == len(names) and all(finite(v) for v in x)
                             and isinstance(pick, dict) and pick.get('mint') == mint and type(pick.get('t')) is int
                             and pick['t'] == t and finite(pick.get('size')) and pick['size'] == ev[3] and ev[3] > 0
                             and type(pick.get('horizon')) is int and 1 <= pick['horizon'] <= 60)
                    counts['signals'] += 1
                    pending = {'clock': stamp, 'bought': None, 'scope': scope, 'size': ev[3],
                               'tainted': discontinuity or capital is None, 'bounded': bounded, 'exit_window': None,
                               'buy_due': t+delay if bounded else None, 'decision_id': digest([sid, profile, mint, t, scope]),
                               'x': (tuple(map(float, x)) + (float(pick['horizon']), float(ev[3]))) if valid else None}
                    if not valid:
                        counts['signals_without_verified_features'] += 1
                    if not bounded:
                        counts['signals_unbounded_under_declared_horizon'] += 1
                    continue
                if kind == 'HOLD':
                    continue
                if pending is None:
                    counts['orphan_lifecycle_events'] += 1
                    continue
                if kind == 'BUY':
                    require(pending['bought'] is None and stamp > pending['clock'] and ev[3] == pending['size'],
                            'duplicate/mis-timed BUY or position size changed')
                    pending['bought'] = stamp
                    if pending['buy_due'] is not None and t != pending['buy_due']:
                        pending['tainted'] = True
                        counts['buys_outside_signal_delay'] += 1
                    continue
                if kind == 'EXIT_REQUEST':
                    pos = p.get('position')
                    due, deadline = (pos.get('exit_due'), pos.get('deadline')) if isinstance(pos, dict) else (None, None)
                    if (pending['exit_window'] is not None or not isinstance(pos, dict) or pos.get('mint') != mint
                            or pending['bought'] is None or type(due) is not int or type(deadline) is not int
                            or due != t + 1 or not due <= deadline <= t + 4):
                        pending['tainted'] = True
                    else:
                        pending['exit_window'] = (due, deadline)
                    continue
                labels_ok = (pending['bought'] is not None and stamp > pending['bought']
                             and not pending['tainted'] and pending['bounded'] and pending['x'] is not None
                             and stamp - pending['clock'] <= max_horizon and pending['exit_window'] is not None)
                window = pending['exit_window']
                if kind == 'SELL':
                    if labels_ok and window[0] <= t <= window[1]:
                        require(ev[3] >= -pending['size'] - 1e-8, 'priced net P&L below negative stake')
                        examples.append(Example(pending['clock'], stamp, pending['x'], float(ev[3]), True,
                                                pending['scope'], pending['decision_id']))
                        counts['priced_eligible'] += 1
                    else:
                        counts['priced_but_not_eligible'] += 1
                elif kind == 'UNKNOWN':
                    # UNKNOWN's numeric value is a stress assumption, NOT realized P&L, even for an intact window.
                    if labels_ok and t == window[1]:
                        examples.append(Example(pending['clock'], stamp, pending['x'], None, False,
                                                pending['scope'], pending['decision_id']))
                        counts['mature_no_exit_quote'] += 1
                    else:
                        counts['unknown_exit_not_labelled'] += 1
                elif kind == 'CANCEL':
                    require(pending['bought'] is None, 'CANCEL after BUY')
                    counts['cancelled_unlabelled'] += 1
                pending = None
        if pending is not None:
            counts['right_censored_unlabelled'] += 1
        require(had_tick, 'session has no ticks')
        intervals.append((created, prev_ns))
    intervals.sort()
    require(all(a[1] < b[0] for a, b in zip(intervals, intervals[1:])), 'session time spans overlap')
    require(expected_names is not None, 'no input journals')
    return sorted(examples, key=lambda a: a.decision_ns), dict(counts), expected_names + ['@selected_horizon', '@selected_size_usd']


def split(rows, validation_ns, test_ns, horizon_seconds):
    require(validation_ns < test_ns, 'training calendar must be ordered')
    horizon = horizon_seconds * NS
    parts = [[], [], []]
    purged = 0
    for row in rows:
        decision, label = row.decision_ns, row.label_ns
        require(decision < label <= decision + horizon, 'label outside full allowed horizon')
        idx = 0 if decision < validation_ns else (1 if decision < test_ns else 2)
        boundary = validation_ns if idx == 0 else test_ns
        if idx < 2 and max(label, decision + horizon) >= boundary:
            purged += 1
        else:
            parts[idx].append(row)
    return parts, purged


def cuda_module():
    try:
        import torch
    except ImportError as e:
        raise Invalid('CUDA explicitly requested; install a compatible CUDA PyTorch build (CPU needs only NumPy)') from e
    require(torch.cuda.is_available(), 'CUDA explicitly requested but PyTorch cannot access a CUDA device')
    return torch


def capability():
    try:
        torch = cuda_module()
    except Invalid as e:
        return {'cpu_numpy': True, 'cuda': False, 'why': str(e)}
    return {'cpu_numpy': True, 'cuda': True, 'device_name': torch.cuda.get_device_name(0)}


def model(head, parts, min_rows, torch):
    regression = head == 'net_pnl_usd'
    sets = []
    for part in parts:
        cohort = [a for a in part if not regression or a.pnl is not None]
        sets.append((np.array([a.x for a in cohort]),
                     np.array([a.pnl if regression else a.available for a in cohort], dtype=float)))
    n = [len(y) for _, y in sets]
    label = ('modeled net USD P&L conditioned on known priced closes' if regression
             else 'quote observed inside an intact recorded exit-request window, conditional on BUY')
    head_report = {'label': label, 'rows_train_validation_test': n}
    if not all(v >= min_rows for v in n):
        return {**head_report, 'status': 'blocked_insufficient_labels'}
    x, y = sets[0]
    if not regression and np.unique(y).size != 2:
        return {**head_report, 'status': 'blocked_needs_both_training_classes'}
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std < 1e-9] = 1.
    require(np.isfinite(mean).all() and np.isfinite(std).all(), 'scaled features exceed numerical range')

    def scale(z):
        return np.clip((z-mean)/std, -8., 8.)

    def sigmoid(z):
        return 1. / (1. + np.exp(-np.clip(z, -30., 30.)))

    x, base = scale(x), float(y.mean())
    if regression:
        # Ridge around the train-only constant comparator; bounded dimension from the input schema.
        yy = y - base
        if torch is None:
            w = np.linalg.solve(x.T@x/len(x) + .1*np.eye(x.shape[1]), x.T@yy/len(x))
        else:
            xx = torch.as_tensor(x, device='cuda', dtype=torch.float64)
            yy = torch.as_tensor(yy, device='cuda', dtype=torch.float64)
            eye = torch.eye(x.shape[1], device='cuda', dtype=torch.float64)
            w = torch.linalg.solve(xx.T@xx/len(x)+.1*eye, xx.T@yy/len(x)).cpu().numpy()
        b = base
    elif torch is None:
        w, b = np.zeros(x.shape[1]), float(np.log(base/(1-base)))
        step = 1. / (np.max(np.sum(x*x, axis=1))*.25 + .26)
        for _ in range(160):
            err = sigmoid(x@w+b)-y
            w -= step * (x.T@err/len(x) + .01*w)
            b -= step * err.mean()
    else:
        xx = torch.as_tensor(x, device='cuda', dtype=torch.float32)
        yy = torch.as_tensor(y, device='cuda', dtype=torch.float32)
        ww = torch.zeros(x.shape[1], device='cuda')
        bb = torch.tensor(np.log(base/(1-base)), device='cuda', dtype=torch.float32)
        step = 1. / (np.max(np.sum(x*x, axis=1))*.25 + .26)
        for _ in range(160):
            err = torch.sigmoid((xx@ww+bb).clamp(-30., 30.)) - yy
            ww -= step * ((xx.T@err)/len(x) + .01*ww)
            bb -= step * err.mean()
        torch.cuda.synchronize()
        w, b = ww.cpu().numpy(), bb.item()
    scores = {}
    for name, (xx, yy) in zip(('train', 'validation', 'test'), sets):
        linear = scale(xx)@w+b
        pred = linear if regression else sigmoid(linear)
        err, baseline_error = pred-yy, base-yy
        if regression:
            scores[name] = {'n': len(yy), 'mae_candidate_usd': float(np.abs(err).mean()),
                            'mae_train_mean_baseline_usd': float(np.abs(baseline_error).mean()),
                            'mse_candidate_usd2': float(np.mean(err**2)),
                            'mse_train_mean_baseline_usd2': float(np.mean(baseline_error**2))}
        else:
            scores[name] = {'n': len(yy), 'available': int(yy.sum()),
                            'brier_candidate': float(np.mean(err**2)),
                            'brier_train_prevalence_baseline': float(np.mean(baseline_error**2))}
    return {**head_report, 'status': 'research_only_do_not_autoload', 'metrics': scores,
            'train_only_constant_baseline': base,
            'candidate': {'mean': mean.tolist(), 'std': std.tolist(), 'weights': w.tolist(), 'bias': float(b)}}


def fit_rows(rows, names, counts, validation_ns, test_ns, horizon_seconds, min_rows, device):
    torch = cuda_module() if device == 'cuda' else None
    parts, purged = split(rows, validation_ns, test_ns, horizon_seconds)
    scopes = {item.scope for part in parts for item in part}
    require(len(scopes) <= 1, 'mixed weights/settings: train a separate unchanged-policy cohort')
    heads = {name:model(name, parts, min_rows, torch) for name in ('net_pnl_usd', 'exit_quote_available')}
    require(any(h['status'] == 'research_only_do_not_autoload' for h in heads.values()),
            f'no trainable heads: {heads}; observed counts={counts}')
    return {'schema': FORM, 'status': 'research_only_do_not_autoload',
            'device': device, 'device_name': torch.cuda.get_device_name(0) if torch else 'NumPy CPU',
            'scope_sha256': next(iter(scopes)), 'horizon_seconds': horizon_seconds, 'validation_start_ns': validation_ns,
            'test_start_ns': test_ns, 'counts': counts, 'purged': purged, 'heads': heads,
            'inputs': names, 'cohort_sha256': digest([[a.decision_id, a.decision_ns, a.label_ns, a.x, a.pnl, a.available]
                                                     for part in parts for a in part])}

def wall(text):
    try:
        at = datetime.fromisoformat(text)
        require(at.tzinfo is not None and not at.microsecond, 'cutoffs require timezone and whole seconds')
        return int(at.timestamp()) * NS
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('devices', help='check the local runtime, not a GPU promise')
    fit = sub.add_parser('fit')
    fit.add_argument('journals', nargs='+', type=Path)
    fit.add_argument('--profile', choices=('20', '100'), required=True)
    fit.add_argument('--validation-start', type=wall, required=True)
    fit.add_argument('--test-start', type=wall, required=True)
    fit.add_argument('--max-label-seconds', default=75, type=int,
                     help='complete bounded label window; at least hold + delay + 1, up to 3600 s')
    fit.add_argument('--min-rows', default=50, type=int)
    fit.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    fit.add_argument('--out', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == 'devices':
            print(encoded(capability()))
            return 0
        require(args.out.suffix == '.json' and not args.out.exists(), 'output must be a new .json candidate, not an existing file')
        require(2 <= args.min_rows and 1 <= args.max_label_seconds <= 3600, 'invalid minimum sample or horizon')
        if args.device == 'cuda':
            cuda_module()  # Fail explicitly before reading private data; never fallback silently.
        ex, counts, names = collect(args.journals, args.profile, args.max_label_seconds)
        candidate = fit_rows(ex, names, counts, args.validation_start, args.test_start,
                             args.max_label_seconds, args.min_rows, args.device)
        candidate['input_kind'] = 'schema1_paper_journal_not_chain_execution'
        doc = encoded(candidate) + '\n'
        with args.out.open('x', encoding='utf-8') as f:
            f.write(doc)
        print(encoded({'schema': FORM, 'status': candidate['status'], 'counts': counts, 'purged': candidate['purged'],
                       'heads': {name: {k: v for k, v in head.items() if k != 'candidate'}
                                 for name, head in candidate['heads'].items()}}))
        return 0
    except (OSError, ValueError, OverflowError) as e:
        print('blocked: ' + str(e), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
