"""Read-only proof of a historical Pump curve swap's quote denomination."""
import argparse
import hashlib
import json
from pathlib import Path

PUMP = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
WSOL = "So11111111111111111111111111111111111111112"
USDC = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
ZERO = "11111111111111111111111111111111"
ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
VALUES = {c: i for i,c in enumerate(ALPHABET)}
# Discriminators and (base mint, quote mint or implicit native, curve) indices,
# from pump-fun/pump-public-docs at 3c6721a67c0b206b39130b454c8ba22a83ce972e.
SWAPS = {
    "66063d1201daebea": ("buy", "buy", 2, None, 3),
    "38fc74089edfcd5f": ("buy_exact_sol_in", "buy", 2, None, 3),
    "33e685a4017f83ad": ("sell", "sell", 2, None, 3),
    "b817ee6167c5d33d": ("buy_v2", "buy", 1, 2, 10),
    "c2ab1c46684d5b2f": ("buy_exact_quote_in_v2", "buy", 1, 2, 10),
    "5df6823ce7e940b2": ("sell_v2", "sell", 1, 2, 10),
    # Pump public IDL e244b35ba70864c029411e81ed1bbd4dee4d2926.
    # V3 buys remain unsupported: they can cross synthetic migration.
    "1c92de7726c469d5": ("sell_v3", "sell", 1, 2, 5),
}

def b58(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 8192:
        raise ValueError("invalid base58 length")
    n = 0
    for ch in value:
        if ch not in VALUES:
            raise ValueError("invalid base58 character")
        n = n * 58 + VALUES[ch]
    return bytes(len(value) - len(value.lstrip("1"))) + n.to_bytes((n.bit_length()+7)//8, "big")

def key(value):
    try:
        return len(b58(value)) == 32
    except ValueError:
        return False

def resolved_sell_v3(tx, msg, accounts, data):
    """Use only the official exact sell layout; refuse unresolved v1 indices."""
    version = tx.get("version")
    if version != "legacy" and not (type(version) is int and version in (0, 1)):
        return False
    if (len(data) != 24 or len(accounts) != 17 or not all(key(k) for k in accounts)
        or accounts[14] != ZERO or accounts[16] != PUMP
        or accounts[2] == WSOL and accounts[4] != "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"):
        return False
    resolved = msg.get("accountKeys")
    if not isinstance(resolved, list) or not resolved:
        return False
    if any(not isinstance(item, dict) or not key(item.get("pubkey")) for item in resolved):
        return False
    if version == 1 and (msg.get("addressTableLookups") or tx["meta"].get("loadedAddresses")
        or any(item.get("source") != "transaction" for item in resolved)):
        return False
    return set(accounts).issubset({item["pubkey"] for item in resolved})


def evidence_digest(result):
    payload = json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()

def proof(rpc, *, mint, signature, slot, side, receipt=None, decision=None):
    """The input RPC response must come from an independently trusted finalized request."""
    out = {"signature":signature,"slot":slot,"mint":mint,"side":side,
           "asset":"unknown","sol_asof":False,"reason":"invalid_transaction"}
    try:
        if not key(mint) or len(b58(signature)) != 64 or type(slot) is not int or slot < 0 or side not in ("buy","sell"):
            return out
        tx = rpc["result"]
        meta = tx["meta"]
        msg = tx["transaction"]["message"]
        if tx["slot"] != slot or tx["transaction"]["signatures"][0] != signature:
            return dict(out,reason="transaction_identity_mismatch")
        if meta["err"] is not None:
            return dict(out,reason="transaction_failed")
        # A null trace is not proof of the absence of competing CPI swaps.
        parents, inner = msg["instructions"], meta["innerInstructions"]
        if not isinstance(parents,list) or not isinstance(inner,list):
            return dict(out,reason="incomplete_instruction_trace")
        rows = [((j,None), ix) for j,ix in enumerate(parents)]
        used = set()
        for group in inner:
            j,index_rows = group["index"], group["instructions"]
            if type(j) is not int or not 0 <= j < len(parents) or j in used or not isinstance(index_rows,list):
                return dict(out,reason="incomplete_instruction_trace")
            used.add(j)
            rows.extend(((j,k),ix) for k,ix in enumerate(index_rows))
        # Overall transaction success cannot substitute for completeness of
        # the individual Pump call trace (including its event CPI).
        logs = meta["logMessages"]
        prefix = "Program " + PUMP
        pump_calls = sum(ix.get("programId")==PUMP for _,ix in rows)
        if (not isinstance(logs,list) or any(not isinstance(x,str) or x=="Log truncated" for x in logs)
            or any(x.startswith(prefix+" failed:") for x in logs)
            or sum(x.startswith(prefix+" invoke [") for x in logs)!=pump_calls
            or sum(x==prefix+" success" for x in logs)!=pump_calls):
            return dict(out,reason="unverified_pump_call_trace")
        witnesses = []
        for pos,ix in rows:
            if "programId" not in ix:
                return dict(out,reason="requires_json_parsed_rpc")
            if ix["programId"] != PUMP:
                continue
            accounts = ix["accounts"]
            if not isinstance(accounts,list):
                return out
            if mint not in accounts:
                continue
            data = b58(ix["data"])
            mapping = SWAPS.get(data[:8].hex())
            if not mapping:
                # This includes create+swap launches and new program versions;
                # no attempt to infer optional create account layout.
                return dict(out,reason="unsupported_target_instruction")
            name, direction, bi, qi, ci = mapping
            if bi >= len(accounts) or accounts[bi] != mint:
                continue
            if name == "sell_v3" and not resolved_sell_v3(tx, msg, accounts, data):
                return dict(out,reason="unverified_sell_v3_layout")
            if len(data)<24 or not key(accounts[ci]):
                return out
            quote = WSOL if qi is None else accounts[qi]
            if not key(quote) or quote == ZERO or quote == mint:
                return dict(out,reason="invalid_instruction_quote")
            user = accounts[8] if name == "sell_v3" else None
            witnesses.append((pos,name,direction,quote,accounts[ci],user))
        if len(witnesses) != 1:
            return dict(out,reason="ambiguous_swap" if witnesses else "no_supported_swap")
        pos,name,direction,quote,curve,user = witnesses[0]
        if direction != side:
            return dict(out,reason="direction_mismatch")
        status = "SOL" if quote == WSOL else "USDC" if quote == USDC else "other"
        out.update(asset=status,quote_mint=quote,curve=curve,instruction=name,
                   outer_instruction=pos[0],inner_instruction=pos[1],
                   evidence_sha256=evidence_digest(tx),reason="observer_clock_unproven")
        if user is not None:
            out["user"] = user
        if status != "SOL":
            return dict(out,reason="non_SOL_denied")
        # Caller supplies a trusted combined local receive journal for these
        # exact transaction bytes and a decision on the same monotonic clock.
        if (isinstance(receipt,dict) and isinstance(decision,dict)
            and receipt.get("signature")==signature and receipt.get("slot")==slot
            and receipt.get("evidence_sha256")==out["evidence_sha256"]
            and isinstance(receipt.get("clock_id"),str) and receipt["clock_id"]
            and receipt["clock_id"]==decision.get("clock_id")
            and type(receipt.get("observed_ns")) is int and type(decision.get("decision_ns")) is int):
            if 0 <= receipt["observed_ns"] < decision["decision_ns"]:
                return dict(out,sol_asof=True,reason="same_observer_proof_before_decision")
            return dict(out,reason="proof_not_available_before_decision")
        return out
    except (ValueError,TypeError,KeyError,IndexError,AttributeError):
        return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rpc",type=Path);p.add_argument("--mint",required=True);p.add_argument("--signature",required=True)
    p.add_argument("--slot",type=int,required=True);p.add_argument("--side",choices=["buy","sell"],required=True)
    p.add_argument("--receipt",type=Path);p.add_argument("--decision",type=Path)
    p.add_argument("--require-asof",action="store_true")
    args=p.parse_args()
    read=lambda path: json.loads(path.read_text()) if path else None
    r=proof(read(args.rpc),mint=args.mint,signature=args.signature,slot=args.slot,side=args.side,
            receipt=read(args.receipt),decision=read(args.decision))
    print(json.dumps(r,sort_keys=True))
    return 2 if args.require_asof and not r["sol_asof"] else 0

if __name__=="__main__":
    raise SystemExit(main())
