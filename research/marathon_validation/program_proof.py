"""One program WS session: blind discovery then fixed-mint proof observation."""
from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import struct
import time
from urllib.error import HTTPError, URLError

from feed import PROGRAM, TAG, WSOL, address, trades
from research.causal_clock.live import complete_trace, finalized_lookup
from research.feedback_train.bridge import verify_quote
from .public_proof import NS, RPC, WS, canonical, horizons


PROTOCOL={
    "transport":"official Solana public RPC", "ws_commitment":"confirmed",
    "proof_commitment":"finalized",
    "subscribe_ack_limit_s":10, "discovery_s":10, "evaluation_s":30, "drain_s":10,
    "program_mentions_once":True,
    "selection":"first two distinct mints with two complete, decoder-observed transactions in pre-window, no returns, no prices and no successful proof used in selection",
    "mints_max":2, "sample_limit_per_mint":5, "eligible_sample_min_spacing_s":2,
    "per_tx_query_offsets_s":[.05,2.4,8.0], "proof_deadlines_s":[1,3,10],
    "http_global_max_in_flight":1, "http_global_min_spacing_s":1.,
    "http_global_hard_call_limit":30, "printed_raw":False, "dedupe_max":25000,
}

def classify_logs(logs, wall):
    """Report concrete decoder causes using the shipped schema; never guess fills.

    All counters are event/log diagnostics, not disjoint transaction classes.
    Authoritative actual rows come only from the shipped Pump decoder.
    """
    parsed=list(trades(logs,wall))
    diag=Counter()
    stack=[]
    for line in logs:
        parts=line.split()
        if len(parts)>=3 and parts[0]=="Program":
            if parts[2]=="invoke":
                stack.append(parts[1])
            elif parts[2] in ("success","failed:") and stack:
                stack.pop()
        if not stack or stack[-1]!=PROGRAM:
            continue
        if line.startswith("Program log: Instruction: "):
            name=line.rsplit(": ",1)[-1]
            if name in {"Buy","Sell","BuyExactSolIn","BuyV2","SellV2","BuyExactQuoteInV2","Create","CreateV2","Migrate","MigrateV2"}:
                diag["ix_"+name]+=1
            else:
                diag["ix_other"]+=1
        if not line.startswith("Program data: "):
            continue
        try:
            raw=base64.b64decode(line[14:],validate=True)
        except ValueError:
            diag["invalid_base64_event"]+=1
            continue
        if raw[:8]!=TAG:
            diag["non_trade_event_discriminator"]+=1
            continue
        diag["recognized_trade_event_discriminator"]+=1
        try:
            _,balance,qty,_,_,evt_s,vsol,vtok=struct.unpack_from("<32sQQ?32sqQQ",raw,8)
            if not (balance and qty and vsol and vtok):
                diag["zero_trade_or_reserve"]+=1
                continue
            if abs(wall-evt_s)>15:
                diag["event_clock_over_15s"]+=1
                continue
            if len(raw)<262:
                diag["short_legacy_trade_shape"]+=1
                continue
            name_len=struct.unpack_from("<I",raw,258)[0]
            offset=262+name_len+1+32
            if len(raw)<offset+4:
                diag["no_extended_quote_offset"]+=1
                continue
            size=struct.unpack_from("<I",raw,offset)[0]
            pos=offset+4+34*size
            if pos+32>len(raw):
                diag["incomplete_extended_quote_bytes"]+=1
            elif address(raw[pos:pos+32]) not in (WSOL,"1"*32):
                diag["explicit_non_native_quote"]+=1
            else:
                diag["extended_native_or_zero_quote_shape"]+=1
        except (ValueError,struct.error):
            diag["bad_trade_event_layout"]+=1
    diag["trade_rows_actually_decoded"]=len(parsed)
    return parsed,diag


def qualify(rows, logs):
    if not complete_trace(logs):
        return []
    repeats=Counter(m for m,_ in rows)
    return [m for m,_ in rows if repeats[m]==1]


def minttag(m):
    return hashlib.sha256(m.encode()).hexdigest()[:16]


def stamp():
    return datetime.now(timezone.utc).isoformat()


async def collect():
    from websockets.asyncio.client import connect

    result={"schema":"meme.marathon.program-proof.v1","protocol":PROTOCOL,
       "protocol_sha256":hashlib.sha256(canonical(PROTOCOL).encode()).hexdigest(),
       "pricing_or_profit_measured":False, "fresh_holdout":False,
       "discovery":{}, "evaluation":{}, "selected_windows":[], "connection":"opening"}
    counts={stage:Counter() for stage in ("discovery","evaluation")}
    parser={stage:Counter() for stage in ("discovery","evaluation")}
    ws_sigs=set()
    seen_earlier=Counter()
    chosen=[]
    sample=defaultdict(list)
    candidates=defaultdict(Counter)
    slot_sigs=defaultdict(lambda: defaultdict(set))
    request_count=Counter()
    mint_requests=defaultdict(Counter)
    lock=asyncio.Lock()
    next_call=0.
    task_list=[]

    async def probe(entry,packet,mint):
        nonlocal next_call
        h=mint_requests[mint]
        for offset in PROTOCOL["per_tx_query_offsets_s"]:
            await asyncio.sleep(max(0,entry["received"]/NS+offset-time.monotonic()))
            async with lock:
                if next_call>time.monotonic():
                    await asyncio.sleep(next_call-time.monotonic())
                age=(time.monotonic_ns()-entry["received"])/NS
                if age>9.15 or request_count["calls"]>=PROTOCOL["http_global_hard_call_limit"]:
                    request_count["skipped_budget_deadline"]+=1
                    h["skipped_budget_deadline"]+=1
                    continue
                request_count["calls"]+=1
                h["calls"]+=1
                next_call=time.monotonic()+PROTOCOL["http_global_min_spacing_s"]
                try:
                    rpc=await asyncio.to_thread(finalized_lookup,RPC,packet[3])
                except HTTPError as err:
                    n=f"http_{err.code}"
                    h[n]+=1
                    continue
                except (TimeoutError,URLError):
                    h["rpc_transport_timeout_or_unreachable"]+=1
                    continue
                except (OSError,ValueError,TypeError):
                    h["rpc_invalid_or_failed"]+=1
                    continue
                if not isinstance(rpc.get("result"),dict):
                    h["finalized_result_null"]+=1
                    continue
                def check():
                    try:
                        q=verify_quote(mint,packet,rpc)
                    except (TypeError,ValueError,RuntimeError,RecursionError):
                        q=None
                    return (q,time.monotonic_ns())
                proved,proof_clock=await asyncio.to_thread(check)
                if not proved:
                    h["finalized_not_exact_native_sol"]+=1
                    return
                entry["proof"]=proof_clock
                h["proof_success"]+=1
            entry["handoff"]=time.monotonic_ns()
            return

    start=boundary=end=None
    discovered=None
    try:
        async with connect(WS,open_timeout=6,close_timeout=2,max_size=4*1024**2) as ws:
            await ws.send(json.dumps({"jsonrpc":"2.0","id":1,"method":"logsSubscribe",
                 "params":[{"mentions":[PROGRAM]},{"commitment":"confirmed"}]}))
            ack=json.loads(await asyncio.wait_for(ws.recv(),PROTOCOL["subscribe_ack_limit_s"]))
            if ack.get("id")!=1 or type(ack.get("result")) is not int:
                raise RuntimeError("no subscription acknowledgement")
            result["connection"]="acknowledged"
            start=time.monotonic_ns()
            boundary=start+round(PROTOCOL["discovery_s"]*NS)
            end=boundary+round(PROTOCOL["evaluation_s"]*NS)
            result["discovery"]["started_utc"]=stamp()
            while time.monotonic_ns()<end:
                try:
                    raw=await asyncio.wait_for(ws.recv(),min(.5,max(.001,(end-time.monotonic_ns())/NS)))
                except TimeoutError:
                    continue
                t=time.monotonic_ns()
                wall=int(time.time())
                if t>=end:
                    break
                stage="discovery" if t<boundary else "evaluation"
                if stage=="evaluation" and discovered is None:
                    discovered=tuple(chosen)
                    result["evaluation"]["first_notification_utc"]=stamp()
                d=counts[stage]
                msg=json.loads(raw)
                if msg.get("method")!="logsNotification" or msg.get("params",{}).get("subscription")!=ack["result"]:
                    d["wrong_envelope"]+=1
                    continue
                d["notifications"]+=1
                nt=msg["params"]["result"]
                v=nt["value"]
                if v.get("err") is not None:
                    d["errored_transaction"]+=1
                    continue
                logs=v.get("logs")
                slot=nt.get("context",{}).get("slot")
                sig=v.get("signature")
                if not isinstance(sig,str) or not isinstance(logs,list) or not logs or type(slot) is not int or slot<0:
                    d["missing_trace_or_slot"]+=1
                    continue
                if sig in ws_sigs:
                    d["duplicate_notification"]+=1
                    continue
                if len(ws_sigs)>=PROTOCOL["dedupe_max"]:
                    d["dedupe_capacity_stop"]+=1
                    break
                ws_sigs.add(sig)
                rows,why=classify_logs(logs,wall)
                q=qualify(rows,logs)
                decoded=time.monotonic_ns()
                parser[stage].update(why)
                if not rows:
                    d["no_current_decoder_candidate"]+=1
                    continue
                if not q:
                    d["ambiguous_or_incomplete"]+=1
                    continue
                d["distinct_unambiguous_decoded_transactions"]+=1
                if stage=="discovery":
                    for m in q:
                        seen_earlier[m]+=1
                        if seen_earlier[m]==2 and len(chosen)<PROTOCOL["mints_max"]:
                            chosen.append(m)
                    continue
                for m in q:
                    if m not in discovered:
                        continue
                    a=candidates[m]
                    a["eligible_decoded_transactions"]+=1
                    slot_sigs[m][slot].add(sig)
                    if len(sample[m])>=PROTOCOL["sample_limit_per_mint"]:
                        a["sample_cap"]+=1
                        continue
                    if sample[m] and t-sample[m][-1]["received"]<NS*PROTOCOL["eligible_sample_min_spacing_s"]:
                        a["fixed_spacing_excluded"]+=1
                        continue
                    entry={"received":t,"decoded":decoded,"slot":slot,"proof":None,"handoff":None}
                    sample[m].append(entry)
                    packet=(t,wall,slot,sig,logs)
                    task_list.append(asyncio.create_task(probe(entry,packet,m)))
            result["connection"]="window_complete" if time.monotonic_ns()>=end else "window_ended_early"
    except Exception as err:
        result["connection_error_type"]=type(err).__name__

    stopped=time.monotonic_ns()
    if task_list:
        _,pending=await asyncio.wait(task_list,timeout=PROTOCOL["drain_s"])
        for task in pending:
            task.cancel()
        await asyncio.gather(*task_list,return_exceptions=True)
        request_count["unsettled_at_drain"]+=len(pending)
    for stage in ("discovery","evaluation"):
        active=result[stage]
        active["diagnostics"]=dict(counts[stage])
        active["parser_diagnostics"]=dict(parser[stage])
    result["discovery"]["observed_seconds"]=max(0,(min(stopped,boundary)-start)/NS) if start else None
    result["discovery"]["mints_seen"]=len(seen_earlier)
    result["evaluation"]["observed_seconds"]=max(0,(min(stopped,end)-boundary)/NS) if boundary else None
    result["http_global"]=dict(request_count)
    for m in chosen:
        items=sample[m]
        tied=sum(len(slot_sigs[m][z["slot"]])>1 for z in items)
        no_ties=[z for z in items if len(slot_sigs[m][z["slot"]])==1]
        result["selected_windows"].append({
            "mint_sha256_prefix":minttag(m),"discovery_candidate_count":seen_earlier[m],
            "diagnostics":dict(candidates[m]),"proof_attempts":dict(mint_requests[m]),
            "sampled_transactions":len(items),"sampled_with_ambiguous_evaluation_slot":tied,
            "deadline_lower_bound_observations":horizons(items),
            "without_within_slot_order_invention_observed_counts":horizons(no_ties)
        })
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    arg=parser.parse_args()
    res=asyncio.run(collect())
    arg.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(arg.out.name)


if __name__=="__main__":
    main()
