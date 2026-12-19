"""Buyer evidence is a program/account role, never identity of a person."""
from research.sol_provenance.prove_quote import PUMP, SWAPS, b58, key, proof

# Slots in the official IDL at the revision in protocol.json.
# Mapping: signing program-user, associated base token account.
USER_SLOT = {"buy": (6, 5), "buy_exact_sol_in": (6, 5),
             "buy_v2": (13, 14), "buy_exact_quote_in_v2": (13, 14)}

def bounds(buyers):
    """Sharp under this evidence class: all unknowns may coincide or be different."""
    buyers=list(buyers)
    known={x for x in buyers if x is not None}
    missing=sum(x is None for x in buyers)
    return max(len(known),int(bool(buyers))), len(known)+missing

def candidate_buy_mints(rpc):
    """Candidate identifiers only. No attribution is implied by discovery."""
    out=set()
    try:
        tx=rpc["result"]; msg=tx["transaction"]["message"]
        trace=list(msg["instructions"])
        for group in tx["meta"].get("innerInstructions") or []: trace.extend(group["instructions"])
        for ix in trace:
            if ix.get("programId")!=PUMP: continue
            mapping=SWAPS.get(b58(ix.get("data",""))[:8].hex())
            if mapping and mapping[1]=="buy" and len(ix.get("accounts",[]))>mapping[2]:
                mint=ix["accounts"][mapping[2]]
                if key(mint):out.add(mint)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError): pass
    return sorted(out)

def role(rpc, *, mint, signature, slot, receipt=None, decision=None):
    """Historical authority from a trusted finalized parsed RPC; causal only with local receipt."""
    p=proof(rpc,mint=mint,signature=signature,slot=slot,side="buy",receipt=receipt,decision=decision)
    out={"signature":signature,"slot":slot,"mint":mint,"evidence_sha256":p.get("evidence_sha256"),"status":"unresolved","reason":p["reason"],"asof":False,"owner":None,"user":None,
         "payer":None,"signers":[],"token_account":None,"route":None,"layout":p.get("instruction")}
    if p.get("asset")!="SOL" or p.get("instruction") not in USER_SLOT:return out
    try:
        tx=rpc["result"]; msg=tx["transaction"]["message"]; meta=tx["meta"]
        keys=msg["accountKeys"]
        if not isinstance(keys,list) or not keys or not all(isinstance(k,dict) and key(k["pubkey"])
            and type(k["signer"]) is bool for k in keys):return dict(out,reason="unverified_key_table")
        names=[k["pubkey"] for k in keys]
        if len(set(names))!=len(names) or not keys[0]["signer"]:return dict(out,reason="ambiguous_key_table_or_payer")
        out.update(payer=names[0],signers=[k["pubkey"] for k in keys if k["signer"]])
        ix=msg["instructions"][p["outer_instruction"]]
        out["route"]="direct" if p["inner_instruction"] is None else "cpi"
        if out["route"]=="cpi":
            group=next(g for g in meta["innerInstructions"] if g["index"]==p["outer_instruction"])
            ix=group["instructions"][p["inner_instruction"]]
        ui,ai=USER_SLOT[p["instruction"]]; user,account=ix["accounts"][ui],ix["accounts"][ai]
        if not key(user) or not key(account) or account not in names:return dict(out,reason="invalid_user_account")
        out.update(user=user,token_account=account)
        def read_balance(rows):
            ms=[b for b in rows if b.get("accountIndex")==names.index(account)]
            if not ms:return None
            if len(ms)!=1 or ms[0]["mint"]!=mint or not key(ms[0]["owner"]):raise ValueError()
            value=ms[0]["uiTokenAmount"]["amount"]
            if not isinstance(value,str) or not value.isascii() or not value.isdigit():raise ValueError()
            return ms[0]["owner"],int(value)
        pre=read_balance(meta["preTokenBalances"]); post=read_balance(meta["postTokenBalances"])
        if post is None:return dict(out,reason="no_owner_after")
        owner,after=post
        if pre is not None and (pre[0]!=owner or after<=pre[1]):return dict(out,reason="no_unique_positive_owner_delta")
        if pre is None:
            # Missing preTokenBalance entry alone does not establish zero. A zero pre-lamport
            # account can be recognized as newly funded in this transaction.
            if meta["preBalances"][names.index(account)]!=0 or after<=0:return dict(out,reason="unknown_pre_balance")
        out["owner"]=owner
        if out["route"]!="direct":return dict(out,reason="routed_owner_not_admitted")
        if user!=owner:return dict(out,reason="user_owner_differ")
        if user not in out["signers"]:return dict(out,reason="user_not_tx_signer")
        return dict(out,status="historical_exact",asof=p["sol_asof"],
                    reason="direct_signing_user_and_credited_owner" if p["sol_asof"] else "historical_only_no_timely_proof")
    except (IndexError,KeyError,TypeError,StopIteration,ValueError,AttributeError):
        return dict(out,reason="incomplete_owner_evidence")
