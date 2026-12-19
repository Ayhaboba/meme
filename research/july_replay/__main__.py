"""July paper replay and chart-event exporter; never sends orders."""
import argparse
import json
from pathlib import Path
import sys

from .engine import run
from .source import demo, load_july


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--demo',action='store_true',help='synthetic fixture; not evidence of performance')
    source.add_argument('--july-archive',type=Path,help='pinned Cented-Mint(1).zip; only its July member is decoded')
    parser.add_argument('--events',type=Path,help='new JSONL file for base-scenario diagnostic chart; fail if exists')
    parser.add_argument('--chart-mint',help='optional event-export filter; does not change policy or account')
    parser.add_argument('--chart-policy', choices=('candidate','random','wait'), help='optional event-export filter')
    args=parser.parse_args()
    if (args.chart_mint or args.chart_policy) and not args.events:
        parser.error('chart filtering requires --events')
    if args.events and args.events.exists():
        parser.error('output already exists: use a new path')
    try:
        plan,tapes,meta=demo() if args.demo else load_july(args.july_archive)
        result,events=run(plan,tapes,meta,args.demo,export=args.events is not None,
                          chart_mint=args.chart_mint,chart_policy=args.chart_policy)
        if args.events:
            with args.events.open('x',encoding='utf-8') as f:
                for r in events:
                    f.write(json.dumps(r,separators=(',', ':'),allow_nan=False)+'\n')
            result['exported_event_count']=len(events)
        json.dump(result,sys.stdout,indent=2,allow_nan=False)
        print()
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
