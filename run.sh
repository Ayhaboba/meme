#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
py=python3
need=('numpy>=1.26,<3' 'websockets>=14,<17')
probe="import numpy, websockets.asyncio.client"
case "${1:-}" in
  --study|--train|--train100) need+=('duckdb>=1.2'); probe+="; import duckdb";;
esac
if ! python3 -c "$probe" 2>/dev/null; then
    py=.venv/bin/python
    if [[ ! -x "$py" ]]; then python3 -m venv .venv; fi
    if ! "$py" -c "$probe" 2>/dev/null; then "$py" -m pip install "${need[@]}"; fi
fi
case "${1:-}" in
  --study)
    "$py" prepare.py
    "$py" experiments.py
    "$py" holdout.py
    "$py" audit.py
    "$py" report.py
    ;;
  --diagnose) shift; exec "$py" -B diagnose_feed.py "$@";;
  --train100) exec "$py" -B retrain100.py;;
  --compare) exec "$py" -B compare.py;;
  --tests) exec "$py" -B -m unittest -v test_agent;;
  --train)
    if [[ ! -f data/july.csv.gz ]]; then "$py" bootstrap.py; fi
    "$py" oracle.py july
    "$py" model.py
    "$py" decisions.py
    ;;
  *) exec "$py" -B paper.py "$@";;
esac
