"""python3 -m research.replay_chart INPUT.jsonl --list | --mint ... --out file.html"""
import argparse
import sys
from pathlib import Path
from .model import CLOCK, POLICIES, list_streams, select
from .view import render


def main(argv=None):
    p = argparse.ArgumentParser(description="Offline chart of recorded replay events; no wallet, no network")
    p.add_argument("input", type=Path)
    p.add_argument("--list", action="store_true", help="list mint / policy / tier / row count")
    p.add_argument("--mint")
    p.add_argument("--policy", choices=POLICIES)
    p.add_argument("--tier", choices=list(CLOCK))
    p.add_argument("--opportunity", help="select one opportunity_id")
    p.add_argument("--from-s", type=int, dest="start")
    p.add_argument("--to-s", type=int, dest="end")
    p.add_argument("--out", type=Path, help="output standalone .html (must differ from input)")
    a = p.parse_args(argv)
    try:
        if a.list:
            print("mint\tpolicy\ttier\trows")
            for stream, count in sorted(list_streams(a.input).items()):
                print(*stream, count, sep="\t")
            return 0
        if a.out is None or a.out.suffix.lower() not in (".html", ".htm"):
            raise ValueError("pass --out report.html")
        if a.out.resolve() == a.input.resolve():
            raise ValueError("input and output must differ")
        rows = select(a.input, a.mint, a.policy, a.tier, a.opportunity, a.start, a.end)
        page = render(rows)
        a.out.write_text(page, encoding="utf-8")
        print(f"{len(rows)} rows; {rows[0]['tier']}; {a.out}")
    except (ValueError, OSError) as exc:
        print(f"chart: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
