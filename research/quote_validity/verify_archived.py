"""Audit only these three public receipts, with no wallet, keys or trading methods."""
import argparse
import base64
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen

from .quote import ceilfee, exact_token_buy_principal

PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
CURVE = "FKq1wTLDoeojYU18PYBMetCp9QVH89MzpzFjKrHff21j"
MINT = "gcZDZXoAsouy1Jkc7oJ8BWJ3BB4qayyovddARx5pump"
SIGS = (
    "52pyGaSU9GDrYrUoiBpuHezxqSMzM6sgjNiGFeQzZiX9VrqDfLXQjUfstZTxstcq2gN6vVG2WxcCjtcFim6PZWkt",
    "2buWCERnVwvwiDBzkVQcptvYfMcKJVeXzci94nEZYih5MS8LdZLaTjJPbuj6Y7NTi1wJh457514Gt7nwxSSQb6vx",
    "37uPQsiGPWFR8LNHvGcwudusEeUGMwFwjLideE3vJoeDQ5cfpexojmxMFmKAyQkFuYjmjDC4zWdjB8K4xMWKinMB",
)


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def rpc(method, params):
    body = json.dumps(dict(id=1, jsonrpc="2.0", method=method, params=params)).encode()
    req = Request("https://api.mainnet-beta.solana.com", data=body, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=20) as r:
        return json.load(r)


def unpack(tx, sig):
    need(tx and tx["meta"]["err"] is None and tx["transaction"]["signatures"][0] == sig, "wrong or failed receipt")
    meta = tx["meta"]
    msg = tx["transaction"]["message"]
    ix = [i for i in msg["instructions"] if i["programId"] == PUMP]
    need(len(ix) == 1 and ix[0]["accounts"][2:4] == [MINT, CURVE], "not the same native curve instruction")
    # One direct Pump instruction; attribute data to the currently executing program.
    stack, events = [], []
    for line in meta["logMessages"]:
        parts = line.split()
        if len(parts) == 4 and parts[0] == "Program" and parts[2] == "invoke":
            stack.append(parts[1])
        elif len(parts) == 3 and parts[0] == "Program" and parts[2] == "success":
            need(stack and stack.pop() == parts[1], "incomplete invocation stack")
        elif line.startswith("Program data: ") and stack and stack[-1] == PUMP:
            data = base64.b64decode(line[14:], validate=True)
            if data[:8].hex() == "bddb7fd34ee661ee":
                events.append(data)
    need(not stack and len(events) == 1, "expected exactly one Pump TradeEvent")
    event = events[0]
    amount, tokens, buy = struct.unpack_from("<QQ?", event, 40)
    vsol, vtoken, rsol, rtoken = struct.unpack_from("<QQQQ", event, 97)
    ci = next(i for i, k in enumerate(msg["accountKeys"]) if k["pubkey"] == CURVE)
    delta = meta["postBalances"][ci] - meta["preBalances"][ci]
    need(delta == (amount if buy else -amount), "curve native delta != event gross")
    return dict(vsol=vsol, vtoken=vtoken, rsol=rsol, rtoken=rtoken, amount=amount,
                tokens=tokens, buy=buy, slot=tx["slot"], index=tx.get("transactionIndex"),
                fee=meta["fee"], wallet=meta["postBalances"][0]-meta["preBalances"][0])


def verify(chain, t0, t1, t2):
    entries = chain["result"]
    need([r["signature"] for r in entries[:2]] == [SIGS[1], SIGS[0]], "not adjacent in curve history")
    a,b,c = (unpack(row["result"], sig) for row,sig in zip((t0,t1,t2), SIGS))
    need(a["buy"] and not b["buy"] and c["buy"], "instruction side changed")
    # Some RPC providers omit transactionIndex in getTransaction; indexes are already
    # proven by getSignaturesForAddress order for this one fixed pair and identical slot.
    need(a["slot"] == b["slot"] < c["slot"], "mismatched ordering")
    if a["index"] is not None and b["index"] is not None:
        need(a["index"] < b["index"], "mismatched intra-slot order")
    sell = b["tokens"] * a["vsol"] // (a["vtoken"] + b["tokens"])
    need(sell <= a["rsol"] and sell == b["amount"] == 987652, "sell gross mismatch")
    buy = exact_token_buy_principal(c["tokens"], b["vsol"], b["vtoken"], b["rtoken"])
    need(buy == c["amount"] == 987653, "buy principal mismatch")
    fees = ceilfee(sell,95) + ceilfee(sell,30)  # independently observed effective fee split
    net = sell - fees
    need(net - b["fee"] - 9600000 == b["wallet"], "sell wallet mismatch")
    need(-buy - ceilfee(buy,95) - ceilfee(buy,30) - c["fee"] == c["wallet"], "buy wallet mismatch")
    return {"buy_principal_lamports": buy, "sell_gross_lamports": sell,
            "sell_after_venue_lamports": net, "buy_wallet_change": c["wallet"],
            "sell_wallet_change_including_unrelated_transfer": b["wallet"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--files", nargs=4, metavar=("ADDRESS_HISTORY","FIRST_BUY","SELL","LAST_BUY"))
    group.add_argument("--rpc", action="store_true", help="four read-only requests to public Solana RPC")
    args = p.parse_args()
    if args.files:
        rows = [json.loads(Path(f).read_text()) for f in args.files]
    else:
        rows = [rpc("getSignaturesForAddress", [CURVE, {"before":SIGS[-1], "limit":5, "commitment":"finalized"}])]
        rows += [rpc("getTransaction", [s, {"encoding":"jsonParsed","commitment":"finalized","maxSupportedTransactionVersion":0}]) for s in SIGS]
    print(json.dumps(verify(*rows), sort_keys=True))
