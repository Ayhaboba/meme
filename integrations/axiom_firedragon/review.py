"""Read an exported extension JSONL or the original meme JSONL without a network."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(path, requested_mint=None):
    counts, gaps = Counter(), Counter()
    mints = set()
    seen_model = set()
    raw_file_mint = None
    earliest = latest = None
    with path.open(encoding='utf-8') as stream:
        for i, line in enumerate(stream,1):
            try:
                row=json.loads(line)
                if not isinstance(row,dict):raise ValueError()
            except ValueError:
                raise ValueError(f'Некорректная запись JSONL в строке {i}') from None
            kind=row.get('type')
            if kind=='session':
                raw_file_mint=row.get('mint')
                continue
            if kind not in ('manual','model_tick','tick'):
                continue
            mint=row.get('mint', raw_file_mint)
            if not isinstance(mint,str) or not mint or (requested_mint and mint!=requested_mint):
                continue
            mints.add(mint)
            if kind=='model_tick' and isinstance(row.get('event'),str):
                if row['event'] in seen_model:
                    counts['duplicate_skipped']+=1
                    continue
                seen_model.add(row['event'])
            at=row.get('recorded_ms')
            if kind=='tick' and type(row.get('recorded_ns')) is int:
                at=row['recorded_ns']//1_000_000
            if type(at) is int:
                earliest=at if earliest is None else min(earliest,at)
                latest=at if latest is None else max(latest,at)
            if kind=='manual':
                counts[f'manual_{row.get("side")}_{row.get("mode")}']+=1
                continue
            counts['model_ticks_seen']+=1
            clocks=row.get('curve_clock')
            if not isinstance(clocks,dict): counts['ticks_without_clock']+=1; continue
            rejected=clocks.get('rejected')
            if isinstance(rejected,dict):
                gaps.update({k:v for k,v in rejected.items() if isinstance(k,str) and type(v) is int and v>=0})
            trades=row.get('trades')
            if isinstance(trades,list): counts['trade_rows_passed_to_model']+=len(trades)
    return dict(mints=sorted(mints),observed_records=counts,market_proof_rejections=gaps,
                first_recorded_ms=earliest,last_recorded_ms=latest,
                coverage='JOURNAL_ONLY_NOT_FULL_MARKET', unknown_exit_prices='not inferred')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('history',type=Path)
    parser.add_argument('--mint')
    args=parser.parse_args()
    print(json.dumps(summarize(args.history,args.mint),ensure_ascii=False,indent=2))


if __name__=='__main__': main()
