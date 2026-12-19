import argparse
import json
import sys
from pathlib import Path

from .registry import atomic_json, ingest, summarize


def main():
    parser = argparse.ArgumentParser(description="Audit experiment ledger summaries")
    parser.add_argument("paths", nargs="*", type=Path, help="Producer *.events.jsonl files")
    parser.add_argument("--directory", type=Path, help="Read producer ledgers matching *.events.jsonl, *.ledger.jsonl or rules-*.jsonl")
    parser.add_argument("--output", type=Path, help="Atomically replace aggregate snapshot")
    args = parser.parse_args()
    paths = list(args.paths)
    if args.directory:
        for pattern in ("*.events.jsonl", "*.ledger.jsonl", "rules-*.jsonl"):
            paths.extend(args.directory.glob(pattern))
    if not paths:
        parser.error("no experiment ledgers found; do not infer zero completed runs")
    try:
        records, torn_paths = ingest(paths)
        result = summarize(records, torn_paths)
        if args.output:
            atomic_json(args.output, result)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError) as exc:
        print(f"registry: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
