"""Audit closed and unresolved paper outcomes without changing the historical book."""
import argparse
import gzip
import json
from pathlib import Path

from agent import ROOT, execution_accounting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('orders', type=Path, nargs='?', default=ROOT / 'reports/examples.json.gz',
                        help='JSON or JSON.gz array of order records')
    args = parser.parse_args()
    opener = gzip.open if args.orders.suffix == '.gz' else open
    with opener(args.orders, 'rt', encoding='utf-8') as src:
        book = json.load(src)
    if not isinstance(book, list):
        parser.error('expected a JSON array of order records')
    print(json.dumps(execution_accounting(book), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
