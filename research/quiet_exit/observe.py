"""Read-only, bounded sampling. Persist raw evidence only in the local run directory."""

import base64
import gzip
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

from solders.pubkey import Pubkey

from research.quote_validity.verify_archived import CURVE, SIGS, verify
from research.sol_provenance.prove_quote import PUMP, SWAPS, WSOL, b58

HERE = Path(__file__).parent
PLAN = json.loads((HERE / "protocol.json").read_text())
RPC = "https://api.mainnet-beta.solana.com"
PROGRAM = Pubkey.from_string(PUMP)
FEE_PROGRAM = "pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ"
FEE = str(
    Pubkey.find_program_address(
        [b"fee_config", bytes(PROGRAM)], Pubkey.from_string(FEE_PROGRAM)
    )[0]
)
GLOBAL = str(Pubkey.find_program_address([b"global"], PROGRAM)[0])
FINAL = {"commitment": "finalized"}
TX = dict(FINAL, encoding="jsonParsed", maxSupportedTransactionVersion=1)
V3 = {
    bytes(d).hex(): (name, side, 1, 2, 5)
    for name, side, d in (
        ("buy_v3", "buy", [7, 5, 29, 196, 245, 23, 101, 80]),
        ("buy_exact_quote_in_v3", "buy", [225, 247, 80, 30, 213, 179, 132, 136]),
        ("sell_v3", "sell", [28, 146, 222, 119, 38, 196, 105, 213]),
    )
}
CREATE = {"181ec828051c0777", "d6904cec5f8b31b4"}
ALLOWED = {
    "getBlock",
    "getSlot",
    "getTransaction",
    "getSignaturesForAddress",
    "getMultipleAccounts",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)


def rpc(method, params, timeout=16):
    if method not in ALLOWED:
        raise ValueError("read only")
    body = json.dumps(
        {"id": 1, "jsonrpc": "2.0", "method": method, "params": params}
    ).encode()
    req = Request(RPC, data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        if response.geturl() != RPC:
            raise ValueError("redirect")
        raw = response.read(32 * 1024**2 + 1)
    received = time.monotonic_ns()
    if len(raw) > 32 * 1024**2:
        raise ValueError("oversize")
    msg = json.loads(raw)
    if msg.get("id") != 1 or msg.get("error") or msg.get("result") is None:
        raise ValueError(str(msg.get("error", "missing result"))[:160])
    return msg["result"], received, digest(raw)


def fetch(method, params):
    for attempt in range(3):
        try:
            return rpc(method, params)
        except (ValueError, OSError) as exc:
            if attempt == 2:
                return None, None, str(exc)[:180]
            time.sleep(2**attempt)


def pda(mint):
    return str(
        Pubkey.find_program_address(
            [b"bonding-curve", bytes(Pubkey.from_string(mint))], PROGRAM
        )[0]
    )


def instructions(row):
    inner = {
        g["index"]: g["instructions"] for g in row["meta"]["innerInstructions"] or []
    }
    for i, ix in enumerate(row["transaction"]["message"]["instructions"]):
        yield (i, None), ix
        for j, sub in enumerate(inner.get(i, [])):
            yield (i, j), sub


def discover(slot):
    block, _, sha = fetch("getBlock", [slot, dict(TX, rewards=False)])
    rows = []
    if block:
        for index, row in enumerate(block["transactions"]):
            if row["meta"]["err"] is not None:
                continue
            for path, ix in instructions(row):
                if ix["programId"] != PUMP or not ix.get("data"):
                    continue
                tag = b58(ix["data"])[:8].hex()
                layout = SWAPS.get(tag) or V3.get(tag)
                if tag in CREATE:
                    layout = ("create", None, 0, None, 2)
                if not layout:
                    continue
                name, _, mi, qi, ci = layout
                acc = ix["accounts"]
                if len(acc) <= ci or (qi is not None and acc[qi] != WSOL):
                    continue
                if pda(acc[mi]) != acc[ci]:
                    continue
                rows.append(
                    {
                        "mint": acc[mi],
                        "curve": acc[ci],
                        "slot": slot,
                        "index": index,
                        "signature": row["transaction"]["signatures"][0],
                        "path": path,
                        "instruction": name,
                    }
                )
    return {"slot": slot, "evidence": sha, "available": bool(block), "rows": rows}


def parity():
    params = [CURVE, dict(FINAL, before=SIGS[-1], limit=5)]
    checks = [fetch("getSignaturesForAddress", params)]
    checks += [
        fetch("getTransaction", [s, dict(TX, maxSupportedTransactionVersion=0)])
        for s in SIGS
    ]
    amounts = verify(*[{"result": r[0]} for r in checks])
    return {"lamports": amounts, "sha256": [r[2] for r in checks]}


def sample(keys, clock, t0, i):
    target = t0 + int(i * PLAN["period_s"] * 1e9)
    time.sleep(max(0, (target - time.monotonic_ns()) / 1e9))
    stamp = {"clock": clock, "number": i, "sent": time.monotonic_ns()}
    if stamp["sent"] - target > 500_000_000:
        return dict(stamp, error="missed_poll")
    try:
        data, received, sha = rpc(
            "getMultipleAccounts",
            [keys, dict(FINAL, encoding="base64")],
            PLAN["max_rpc_s"],
        )
        if len(data["value"]) != len(keys):
            raise ValueError("account count")
        for a in data["value"]:
            if a:
                base64.b64decode(a["data"][0], validate=True)
        return dict(
            stamp,
            slot=data["context"]["slot"],
            received=received,
            decoded=time.monotonic_ns(),
            accounts=data["value"],
            sha256=sha,
        )
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        return dict(stamp, error=str(exc)[:160])


def capture(folder):
    folder.mkdir(parents=True, exist_ok=False)
    checks = parity()
    last, _, _ = fetch("getSlot", [FINAL])
    if not last:
        raise ValueError("finalized slot unavailable")
    slots = [last - PLAN["spacing"] * i for i in reversed(range(PLAN["block_count"]))]
    with ThreadPoolExecutor(3) as pool:
        blocks = list(pool.map(discover, slots))
    panel = {}
    for block in blocks:
        for row in block["rows"]:
            panel.setdefault(row["mint"], dict(row, count=0))
            panel[row["mint"]]["count"] += 1
    selected = list(panel.values())[: PLAN["max_panel"]]
    if not selected:
        raise ValueError("no panel, do not report as an empty market")
    keys = [GLOBAL, FEE] + [v[k] for v in selected for k in ("curve", "mint")]
    clock = uuid.uuid4().hex
    start = time.monotonic_ns()
    header = {
        "protocol": PLAN,
        "clock": clock,
        "start": start,
        "utc_ns": time.time_ns(),
        "checks": checks,
        "blocks": blocks,
        "panel": selected,
        "keys": keys,
        "rpc": RPC,
    }
    write(folder / "panel.json", header)
    print("Fixed panel", len(selected), "of", len(panel), flush=True)
    total = int(PLAN["probe_end_s"] / PLAN["period_s"]) + 1
    with (
        gzip.open(folder / "samples.jsonl.gz", "xt") as f,
        ThreadPoolExecutor(5) as pool,
    ):
        jobs = [pool.submit(sample, keys, clock, start, i) for i in range(total)]
        for job in as_completed(jobs):
            row = job.result()
            row["published"] = time.monotonic_ns()
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
            f.flush()
    print("Finished independent polling", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    capture(parser.parse_args().folder)
