"""Bounded paired public HTTP transport control; no live trade or quote claims."""
import argparse
from collections import defaultdict, Counter
import hashlib
import json
from pathlib import Path
import random
import signal
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from feed import trades
from research.causal_clock.live import complete_trace
from research.feedback_train.bridge import verify_quote

ENDPOINTS = {
    "beta": "https://api.mainnet-beta.solana.com",
    "official": "https://api.mainnet.solana.com",
    "publicnode": "https://solana-rpc.publicnode.com",
}
# Previously finalized examples in reports/research/sol-quote-proof.md.
SIGNATURES = {
    "native_buy": "37uPQsiGPWFR8LNHvGcwudusEeUGMwFwjLideE3vJoeDQ5cfpexojmxMFmKAyQkFuYjmjDC4zWdjB8K4xMWKinMB",
    "native_legacy_sell": "5HcrxKbW6upXE6akZwr9U2ih1otxGr5pitWH3yTJ6sBaDmuHpKgr6jSUkqDnt4rzYSyjuk46NeQb5eKmoXrAU1Pc",
    "native_v2_sell": "3Bp3NT8UQ2WiwTNt18UMdStNdtKa3hVDGgE5PLozAd475whq6AWb78GLER4sv54qG6jjABiw5TZ2QP15yNkCiiJj",
}
SEED = 51020261219
BUDGETS = (.65, 5.)
PACE = 1.25
LIMIT = 4 * 1024**2
PROTOCOL = {"fixed_sample": SIGNATURES, "endpoint_map": ENDPOINTS, "budgets_s": BUDGETS,
            "balance": "shuffle signature order and endpoints; alternate short vs long first by pair",
            "seed": SEED, "minimum_s_between_finished_and_next_start": PACE,
            "concurrency": 1, "retries": 0, "body_limit": LIMIT,
            "method": "getTransaction finalized jsonParsed maxSupportedTransactionVersion=0",
            "fresh_probe_gate": "same endpoint exact finalized records >=2/3 and >=1 exact native parser success within 5s wall"}
PROTOCOL_SHA = hashlib.sha256(json.dumps(PROTOCOL, sort_keys=True, separators=(",",":")).encode()).hexdigest()


class WallTimeout(TimeoutError): pass


def alarm(_sig, _frame):
    raise WallTimeout("whole HTTP operation expired")


def schedule():
    rng = random.Random(SEED)
    sample = list(SIGNATURES)
    rng.shuffle(sample)
    pair = 0
    for name in sample:
        providers = list(ENDPOINTS)
        rng.shuffle(providers)
        # Interleave across endpoints: first half uses alternating within-pair order;
        # inverse half reverses that order and pairs each stimulus exactly once.
        conditions=[]
        for host in providers:
            conditions.append((host, pair % 2))
            pair+=1
        for half in (0,1):
            for host,direction in conditions:
                yield name, host, BUDGETS[direction ^ half]


def analyze(out, sig):
    if not isinstance(out,dict) or out.get("id") != 1 or out.get("error") is not None:
        return "rpc_error", None
    r=out.get("result")
    if r is None:
        return "null", None
    if not isinstance(r,dict):
        return "malformed_result",None
    if r.get("transaction",{}).get("signatures",[None])[0:1] != [sig]:
        return "wrong_signature",None
    try:
        logs=r["meta"]["logMessages"]
        wall=r["blockTime"]
        if not isinstance(logs,list) or type(wall) is not int:
            return "exact_record","missing_blocktime_or_logs"
        if not complete_trace(logs):
            return "exact_record","incomplete_trace"
        decoded=list(trades(logs,wall))
        if not decoded:
            return "exact_record","not_decoded"
        native=[m for m,_ in decoded if verify_quote(m,(0,wall,r["slot"],sig,logs),out)]
        return "exact_record","native_verified" if native else "native_not_verified"
    except (AttributeError,TypeError,KeyError,ValueError,RecursionError):
        return "exact_record","parser_invalid"


def read_case(name, host, budget):
    endpoint=ENDPOINTS[host]
    sig=SIGNATURES[name]
    data=json.dumps(dict(jsonrpc="2.0",id=1,method="getTransaction",params=[
         sig,dict(encoding="jsonParsed",commitment="finalized",maxSupportedTransactionVersion=0)])).encode()
    q=Request(endpoint,data=data,headers={"Content-Type":"application/json"})
    start=time.monotonic()
    out, parsed, ecode=None,None,None
    started_parse=None
    try:
        signal.setitimer(signal.ITIMER_REAL,budget)
        with urlopen(q,timeout=budget) as reply:
            if reply.geturl()!=endpoint:
                out="redirect_rejected"
            else:
                data=reply.read(LIMIT+1)
        if out is None:
            if len(data)>LIMIT:
                out="body_too_large"
            else:
                r=json.loads(data)
                started_parse=time.monotonic()
                out,parsed=analyze(r,sig)
    except HTTPError as e:
        out,ecode="http_error",e.code
    except (TimeoutError,URLError) as e:
        reason=getattr(e,"reason",e)
        out=("completion_budget" if started_parse is not None else "transport_timeout") if isinstance(reason, TimeoutError) else "transport_error"
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,RecursionError):
        out="invalid_response"
    except OSError:
        out="transport_error"
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
    end=time.monotonic()
    return dict(sample=name,endpoint=host,budget_s=budget,result=out,parser=parsed,http_error=ecode,
                elapsed_s=round(end-start,5),
                transport_plus_json_s=round(started_parse-start,5) if started_parse else None,
                remaining_parser_s=round(end-started_parse,5) if started_parse else None)


def summarize(rows):
    groups=defaultdict(Counter)
    for r in rows:
        k=r["endpoint"]+"/"+str(r["budget_s"])
        groups[k]["n"]+=1
        groups[k][r["result"]]+=1
        if r["parser"]: groups[k]["parser_"+r["parser"]]+=1
    return {k:dict(v) for k,v in sorted(groups.items())}


def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out",type=Path,required=True)
    opt=arg.parse_args()
    signal.signal(signal.SIGALRM,alarm)
    rows=[]
    for name,host,budget in schedule():
        rows.append(read_case(name,host,budget))
        time.sleep(PACE)
    g=summarize(rows)
    allowed=[host for host in ENDPOINTS if g[host+"/5.0"].get("exact_record",0)>=2
             and g[host+"/5.0"].get("parser_native_verified",0)>=1]
    result=dict(protocol_sha=PROTOCOL_SHA,measurements=rows,summary=g,
                fresh_observation_eligible_endpoints=allowed, raw_published=False)
    opt.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(g,sort_keys=True))


if __name__=="__main__":
    main()
