"""Bounded public Pump.fun capture/proof sampler. No accounts, orders or raw output.

This is not the shipped one-second admission path, does not certify price freshness
or exact execution, and cannot measure costs or prove a missed quote unavailable.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import Request, urlopen

from feed import trades, validate_mint
from research.causal_clock.live import complete_trace, finalized_lookup
from research.feedback_train.bridge import verify_quote

WS="wss://api.mainnet-beta.solana.com"
RPC="https://api.mainnet-beta.solana.com"
DEX="https://api.dexscreener.com"
SOL="So11111111111111111111111111111111111111112"

PROTOCOL={
    "source": "DEX Screener latest public profiles",
    "profile_limit": 30,
    "pairs_per_run_max": 1,
    "selection": "first two distinct listed Solana profiles in provider order whose public pair record is Pump.fun/WSOL",
    "selection_filter_excludes": ["price","volume","previous_return","proof_outcome"],
    "mints_max": 2,
    "window_s": 30,
    "connect_and_subscribe_timeout_s": 10,
    "stage_query_offsets_s": [.05,2.4,8.0],
    "latency_deadline_s": [1,3,10],
    "sample_max_per_mint": 6,
    "spacing_s": 2,
    "rpc_max_per_mint": 18,
    "max_concurrent_http": 1,
    "min_http_spacing_s": .8,
    "commitment_ws": "confirmed",
    "commitment_http": "finalized",
    "raw_output": False
}
NS=10**9


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def get_json(path):
    endpoint=DEX+path
    req=Request(endpoint,headers={"Accept":"application/json","User-Agent":"meme-research-proof-sampler/1"})
    with urlopen(req,timeout=6) as reply:
        if reply.geturl()!=endpoint:
            raise ValueError("redirected public API endpoint")
        raw=reply.read(4*1024**2+1)
    if len(raw)>4*1024**2:
        raise ValueError("public API result exceeds byte budget")
    return json.loads(raw)


def profile_candidates(profiles):
    if not isinstance(profiles,list):
        raise ValueError("expected public profiles array")
    candidates=[]
    for row in profiles:
        if not isinstance(row,dict) or row.get("chainId")!="solana":
            continue
        try:
            a=validate_mint(row.get("tokenAddress",""))
        except (ValueError,TypeError,AttributeError):
            continue
        if a not in candidates:
            candidates.append(a)
        if len(candidates)==PROTOCOL["profile_limit"]:
            break
    return candidates


def choose(candidates, pairs):
    if not isinstance(pairs,list):
        raise ValueError("expected public pairs array")
    eligible={r["baseToken"]["address"] for r in pairs if isinstance(r,dict)
         and r.get("chainId")=="solana" and r.get("dexId")=="pumpfun"
         and isinstance(r.get("baseToken"),dict) and isinstance(r.get("baseToken",{}).get("address"),str)
         and isinstance(r.get("quoteToken"),dict) and r["quoteToken"].get("address")==SOL}
    return [a for a in dict.fromkeys(candidates) if a in eligible][:PROTOCOL["mints_max"]]


def select_mints():
    c=profile_candidates(get_json("/token-profiles/latest/v1"))
    p=get_json("/tokens/v1/solana/"+",".join(c)) if c else []
    return choose(c,p),len(c),len(p)


def valid_latency(z, field):
    stamp=z.get(field)
    if stamp is None:
        return None
    if stamp<z["received"] or (field in ("proof","handoff") and stamp<z["decoded"]) or (
                  field=="handoff" and (z.get("proof") is None or stamp<z["proof"])):
        return None
    return (stamp-z["received"])/NS


def horizons(items):
    counts={}
    for k in ("decoded","proof","handoff"):
        values=[valid_latency(z,k) for z in items]
        good=[v for v in values if v is not None]
        count={str(n):sum(s<=n for s in good) for n in PROTOCOL["latency_deadline_s"]}
        counts[k]={"within_s":count,"fractions_among_sampled":{n:v/len(items) if items else None for n,v in count.items()},
                   "observed_stage":len(good),
                   "observed_stage_p50_ms":1000*statistics.median(good) if good else None,
                   "observed_stage_max_ms":1000*max(good) if good else None}
    return counts


async def observe(mint):
    from websockets.asyncio.client import connect

    name=hashlib.sha256(mint.encode()).hexdigest()[:16]
    diagnostics=Counter()
    sample=[]
    attempted=Counter()
    phase="connecting"
    seen=set()
    lock=asyncio.Lock()
    next_call=0.
    async def probe(entry,packet):
        nonlocal next_call
        while entry["todo"]:
            offset=entry["todo"].pop(0)
            wait=entry["received"]/NS+offset-time.monotonic()
            if wait>0:
                await asyncio.sleep(wait)
            async with lock:
                if next_call>time.monotonic():
                    await asyncio.sleep(next_call-time.monotonic())
                age=(time.monotonic_ns()-entry["received"])/NS
                if age>9.2 or attempted["calls"]>=PROTOCOL["rpc_max_per_mint"]:
                    attempted["skipped_budget_or_late"]+=1
                    continue
                attempted["calls"]+=1
                next_call=time.monotonic()+PROTOCOL["min_http_spacing_s"]
                try:
                    rpc=await asyncio.to_thread(finalized_lookup,RPC,packet[3])
                except Exception:
                    attempted["rpc_failure"]+=1
                    continue
                if not isinstance(rpc.get("result"),dict):
                    attempted["finalized_unavailable"]+=1
                    continue
                try:
                    proof_result=await asyncio.to_thread(verify_quote,mint,packet,rpc)
                except (ValueError,TypeError,RuntimeError,RecursionError):
                    attempted["proof_error"]+=1
                    continue
                if not proof_result:
                    attempted["no_exact_native_sol_proof"]+=1
                    return
                entry["proof"]=time.monotonic_ns()
                attempted["proof_success"]+=1
            # Asynchronous handoff observation in the event loop, not a decision or a new price.
            await asyncio.sleep(0)
            entry["handoff"]=time.monotonic_ns()
            return

    tasks=[]
    last_sampling=0
    start=time.monotonic_ns()
    finish=None
    started_utc=None
    error=None
    try:
        async with connect(WS,open_timeout=6,close_timeout=2,max_size=4*1024**2) as ws:
            sub={"jsonrpc":"2.0","id":1,"method":"logsSubscribe","params":[{"mentions":[mint]},{"commitment":"confirmed"}]}
            await ws.send(json.dumps(sub))
            ack=json.loads(await asyncio.wait_for(ws.recv(),PROTOCOL["connect_and_subscribe_timeout_s"]))
            if ack.get("id")!=1 or type(ack.get("result")) is not int:
                raise RuntimeError("no subscription acknowledgement")
            phase="subscribed"
            started_utc=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
            start=time.monotonic_ns()
            finish=start+int(PROTOCOL["window_s"]*NS)
            while time.monotonic_ns()<finish:
                try:
                    raw=await asyncio.wait_for(ws.recv(),min(1,max(.001,(finish-time.monotonic_ns())/NS)))
                except TimeoutError:
                    continue
                stamp=time.monotonic_ns()
                wall=int(time.time())
                if stamp>=finish:
                    break
                msg=json.loads(raw)
                if msg.get("method")!="logsNotification" or msg.get("params",{}).get("subscription")!=ack["result"]:
                    diagnostics["wrong_envelope"]+=1
                    continue
                diagnostics["notifications"]+=1
                v=msg["params"]["result"]["value"]
                slot=msg["params"]["result"]["context"].get("slot")
                if v.get("err") is not None:
                    diagnostics["transaction_error"]+=1
                    continue
                sig=v.get("signature")
                if not isinstance(sig,str) or not v.get("logs") or type(slot) is not int or slot<0:
                    diagnostics["missing_trace_or_slot"]+=1
                    continue
                if sig in seen:
                    diagnostics["duplicate_notification"]+=1
                    continue
                if len(seen)>=10000:
                    diagnostics["seen_limit_stop"]+=1
                    break
                seen.add(sig)
                local=[t for m,t in trades(v["logs"],wall) if m==mint]
                decoded=time.monotonic_ns()
                if not local:
                    diagnostics["not_decoded_pump_candidate"]+=1
                    continue
                diagnostics["decoded_pump_candidate"]+=len(local)
                if len(local)!=1 or not complete_trace(v["logs"]):
                    diagnostics["ambiguous_or_incomplete"]+=1
                    continue
                diagnostics["proof_sample_eligible"]+=1
                if len(sample)>=PROTOCOL["sample_max_per_mint"] or stamp-last_sampling<PROTOCOL["spacing_s"]*NS:
                    diagnostics["sampling_budget_or_spacing"]+=1
                    continue
                last_sampling=stamp
                entry={"received":stamp,"decoded":decoded,"slot":slot,"proof":None,"handoff":None,
                       "todo":list(PROTOCOL["stage_query_offsets_s"])}
                sample.append(entry)
                packet=(stamp,wall,slot,sig,v["logs"])
                tasks.append(asyncio.create_task(probe(entry,packet)))
            phase="window_complete"
    except (OSError,ValueError,RuntimeError,TimeoutError) as err:
        error=type(err).__name__
    except Exception as err:
        error=type(err).__name__
    observed_end=time.monotonic_ns()
    if tasks:
        done,pending=await asyncio.wait(tasks,timeout=10)
        for t in pending:
            t.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        if pending:
            attempted["pending_at_drain_limit"]+=len(pending)
    same_slot={p for p,n in Counter(z["slot"] for z in sample).items() if n>1}
    return {"mint_sha256_prefix":name,"subscription_phase":phase,"error_type":error,
            "utc_window_started":started_utc,
            "observed_window_s":max(0,(min(observed_end,finish)-start)/NS) if finish else None,
            "sampled_transactions":len(sample),"sampled_same_slot":sum(z["slot"] in same_slot for z in sample),
            "diagnostics":dict(diagnostics),"proof_attempts":dict(attempted),
            "deadline_lower_bound_observations":horizons(sample)}


async def main_async():
    output={"schema":"meme.marathon.public-proof.v1","protocol":PROTOCOL,
           "protocol_sha256":hashlib.sha256(canonical(PROTOCOL).encode()).hexdigest(),
           "pricing_or_profit_measured":False, "fresh_holdout":False}
    try:
        mints,candidates,pairs=await asyncio.to_thread(select_mints)
    except Exception as err:
        return dict(output,selection_error_type=type(err).__name__,windows=[])
    output["selection"]={"profile_solana_candidates":candidates,"pair_rows":pairs,"mint_count":len(mints)}
    output["windows"]=[]
    for mint in mints:
        output["windows"].append(await observe(mint))
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    output=asyncio.run(main_async())
    args.out.write_text(json.dumps(output,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(args.out.name)


if __name__=="__main__":
    main()
