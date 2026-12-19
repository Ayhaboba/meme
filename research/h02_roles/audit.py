"""Offline assurance for a H02 local ledger. Ticks are replayed; stored proofs are re-derived from their transaction body."""
import argparse,collections,hashlib,json
from pathlib import Path
from .stream import check,decode,summary
from research.sol_provenance.prove_quote import PUMP,b58,evidence_digest

def inspect_evidence(path):
    raw=collections.OrderedDict();waiting={};count=collections.Counter();sources=collections.Counter()
    wait_limit=4096
    fields=("native","non_native","role_reason","layout","outer","inner","checked_user","credited_owner","strict_owner","payer","signers","route")
    with Path(path).open() as f:
        for line in f:
            v=json.loads(line);kind=v.get("k")
            if kind=="raw":
                key=(v["sig"],v["slot"],v["mint"]);row=decode(v.get("logs"))
                if row is None or any(v.get(k)!=x for k,x in row.items()):count["raw_decode_mismatch"]+=1
                raw[key]=v
                if len(raw)>wait_limit:raw.popitem(last=False)
            elif kind=="proof":
                key=(v["sig"],v["slot"],v["mint"])
                if key in waiting:count["duplicate_waiting_proof"]+=1
                waiting[key]=v
                if len(waiting)>wait_limit:raise ValueError("unmatched evidence bound exceeded")
            elif kind=="rpc_evidence":
                doc=v.get("body") or {};tx=doc.get("result") or {}
                k=next((k for k in waiting if k[:2]==(v["sig"],v["slot"])),None)
                if k is None:count["body_without_role"]+=1;continue
                q=waiting.pop(k);e=raw.get(k); sources[v.get("source","unknown")]+=1
                if not e:count["body_without_recent_event"]+=1;continue
                if not (tx.get("slot")==k[1] and (tx.get("transaction") or {}).get("signatures",[None])[0]==k[0]
                    and evidence_digest(tx)==q.get("evidence_sha256")):
                    count["body_or_identity_mismatch"]+=1;continue
                c=check(e,doc)
                if any(c.get(x)!=q.get(x) for x in fields):
                    count["rederived_role_mismatch"]+=1;continue
                count["verified_bodies"]+=1
                # Negative-side fingerprint only: a runtime label plus a specific unknown instruction.
                # This is not a trusted v3 IDL mapping; never assign native quote or buyer from it.
                ix=(tx["transaction"]["message"]["instructions"]+
                    [r for g in tx["meta"].get("innerInstructions") or [] for r in g["instructions"]])
                if (not e["buy"] and c.get("role_reason")=="unsupported_target_instruction" and
                    "Program log: Instruction: SellV3" in e["logs"] and any(r.get("programId")==PUMP and
                    k[2] in r.get("accounts",[]) and b58(r["data"])[:8].hex()=="1c92de7726c469d5" for r in ix)):
                    count["unadmitted_sellv3_observed_not_a_buyer"]+=1
    count["proof_without_body"]+=len(waiting)
    errors=sum(count[k] for k in ("raw_decode_mismatch","duplicate_waiting_proof","body_without_role","body_without_recent_event",
                                    "body_or_identity_mismatch","rederived_role_mismatch","proof_without_body"))
    return dict(verification_errors=errors,observations=dict(count),verified_response_sources=dict(sources))

def audit(path):
    path=Path(path);before=path.stat()
    with path.open() as f:r=summary(json.loads(s) for s in f)
    with path.open("rb") as f:r["local_session_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    r["transaction_evidence_audit"]=inspect_evidence(path)
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError("ledger changed during replay: close the collector and retry")
    ticks=sum(m["observed_decision_ticks"] for m in r["per_mint"].values())
    proven=sum(m["decoded_lower"]["ticks"] for m in r["per_mint"].values())
    poss=sum(m["decoded_upper"]["ticks"] for m in r["per_mint"].values())
    r["admission"]=dict(evaluated_token_seconds=ticks,unambiguously_admitted=proven,buyer_or_denomination_unresolved=poss-proven,
        below_threshold_even_in_received_upper=ticks-poss,
        qualified_for_economic_test=False,
        note="One local ledger captures observed flows, not a complete market, a trained forecast, independent dates, or priced trades.")
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--session",required=True);a=p.parse_args()
    r=audit(a.session);print(json.dumps(r,sort_keys=True,indent=2))
    if r["tick_replay_mismatches"] or r["transaction_evidence_audit"]["verification_errors"]:return 3
    return 0 if r["admission"]["evaluated_token_seconds"] and r["status"]!="OPEN_OR_TRUNCATED_PREFIX" else 2
if __name__=="__main__":raise SystemExit(main())
