"""Build the dense display-only example from the pinned October market tape."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
from itertools import groupby
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from research.marathon_models import run as bank
from research.marathon_models.models import sequence, summarized
from research.sequence_retrain import data
from .export import PIN

BEFORE, AFTER = 15, 285


def ordered_ohlc(tape, decision, end):
    rows = [r for r in tape if decision - BEFORE <= r[0] < end]
    keys = [(r[0], *r[6:]) for r in rows]
    if keys != sorted(set(keys)):
        raise ValueError('duplicate or unordered slot/transaction/instruction')
    points = []
    for t, group in groupby(rows, key=lambda a: a[0]):
        g = list(group)
        price = [q[5]*1e9 for q in g]
        points.append([t, price[-1], price[0], max(price), min(price),
                       sum(q[3] for q in g), len(g)])
    return points


def choose(reference, scaled, tapes):
    by_id = {r.id:r for r in scaled}
    for ref in reference:
        other = by_id.get(ref.id)
        if other is None or ref.mint != other.mint or ref.decision_time != other.decision_time:
            continue
        if ref.source != 'pump' or other.source != 'pump':
            continue
        if ref.step_times != other.step_times or ref.steps != other.steps:
            continue
        t = ref.decision_time
        tape = tapes.get(ref.mint, ())
        window = [r for r in tape if t-BEFORE <= r[0] < t+AFTER]
        bins = defaultdict(int)
        for row in window:
            bins[row[0]//5] += 1
        # First chronological common example with >=80% occupied 5s bars,
        # >=60% bars with multiple source trades, and >=3 prior occupied bars.
        # Neither return, status, price change nor model output participates.
        prior = {r[0]//5 for r in window if r[0] < t}
        if len(bins) >= 48 and sum(n>=2 for n in bins.values()) >= 36 and len(prior)>=3:
            return ref, tape
    raise ValueError('no jointly reproducible dense window')


def build(archive, reference, scaled):
    if data.sha(archive) != data.PIN:
        raise ValueError('archive hash mismatch')
    corpora = []
    for path, key in ((reference,'ada_r2'),(scaled,'ols')):
        prereg = json.loads(bank.PREREG.read_text())
        prereg['source_sha256'] = PIN[key][1]
        _,_,rows,*_ = bank.load(path,prereg)
        corpora.append(rows)
    with ZipFile(archive) as z:
        member, tapes, _ = data.read_member(z,'pump')
    ref, tape = choose(*corpora, tapes)
    t = ref.decision_time
    prior = [r for r in tape if t-data.LOOKBACK < r[0] < t]
    reconstructed = tuple(tuple(row) for row in data.features(t,prior)[:-1])
    if tuple(range(t-data.LOOKBACK+1,t))!=ref.step_times or reconstructed!=ref.steps:
        raise ValueError('chart and original model feature input are not identical')
    chart = ordered_ohlc(tape,t,t+600)
    prefix_seconds = int(sum(row[-1] for row in chart if row[0]<t))
    if prefix_seconds!=len(prior):
        # The chart starts 15s before scoring; a 15-bucket training window
        # includes t itself, so the earliest chart-only seconds may precede it.
        matching = sum(row[-1] for row in chart if t-data.LOOKBACK<row[0]<t)
        if matching!=len(prior):
            raise ValueError('feature window and chart aggregation differ')
    width5 = len({r[0]//5 for r in chart if r[0]<t+AFTER})
    vector = summarized(sequence([ref]))[0].tolist()
    return dict(schema='meme.archive_chart.v1',mint=ref.mint,decision=t,
                start=t-BEFORE,end=t+600,default_end=t+AFTER,series=chart,
                prefix=len(prior),bar5_count=width5,
                source='Cented-Mint · Pump.fun/SOL (по метке архива)',
                source_archive_sha256=data.PIN,source_member=member,
                source_venue='pumpfun_sol_archive_tag', feature_summary=vector,
                feature_start=t-data.LOOKBACK+1, feature_end=t-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive','reference','scaled','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    arg = parser.parse_args()
    fixture = build(arg.archive,arg.reference,arg.scaled)
    with arg.out.open('x') as out:
        json.dump(fixture,out,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        out.write('\n')
    print(fixture['mint'],datetime.fromtimestamp(fixture['decision'],timezone.utc),len(fixture['series']),
          fixture['bar5_count'],sum(r[-1] for r in fixture['series']),data.sha(arg.out))


if __name__ == '__main__':
    main()
