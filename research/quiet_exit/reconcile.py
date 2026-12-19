"""Optional one-time backfill of missing finalized metadata, never of live snapshots."""

import argparse
import json
import time
from pathlib import Path

from .observe import FINAL, TX, digest, fetch, write


def load_evidence(folder):
    source = (folder / "evidence.json").read_bytes()
    ev = json.loads(source)
    extra = folder / "retry.json"
    if extra.exists():
        retry = json.loads(extra.read_text())
        if retry["base_sha"] != digest(source):
            raise ValueError("unrelated reconciliation")
        for group in ("headers", "receipts"):
            for key, value in retry[group].items():
                if ev[group][key]["result"] is not None:
                    raise ValueError("cannot replace observed metadata")
                ev[group][key] = value
    return ev


def retry_missing(folder):
    source = (folder / "evidence.json").read_bytes()
    ev = json.loads(source)
    retry = {"base_sha": digest(source), "headers": {}, "receipts": {}}
    for group in ("headers", "receipts"):
        for key, row in ev[group].items():
            if row["result"] is not None:
                continue
            time.sleep(1)
            if group == "headers":
                result, _, sha = fetch(
                    "getBlock",
                    [int(key), dict(FINAL, rewards=False, transactionDetails="none")],
                )
            else:
                result, _, sha = fetch("getTransaction", [key, TX])
            retry[group][key] = {"result": result, "evidence": sha}
    write(folder / "retry.json", retry)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    retry_missing(parser.parse_args().folder)
