"""Focused prospective HTTP fallback. Never admit a pre-start slot; this is NOT a WS first-seen clock."""
import argparse,asyncio,collections,datetime,hashlib,json,os,time,uuid
from pathlib import Path
from urllib.request import Request,urlopen
from .stream import ENDPOINTS,SEC,check,decode,summary,window
from research.sol_provenance.prove_quote import evidence_digest,key
def rpc(url,method,params):
    req=Request(url,json.dumps(dict(jsonrpc="2.0",id=19,method=method,params=params)).encode(),headers={"Content-Type":"application/json","User-Agent":"meme-h02-forward/1"})
    try:
        with urlopen(req,timeout=10) as f:
            if f.geturl()!=url:return "redirect_denied",None,time.monotonic_ns()
            b=f.read(4*1024**2+1);rx=time.monotonic_ns()
        if len(b)>4*1024**2:return "oversize",None,rx
        v=json.loads(b)
        if v.get("id")!=19 or v.get("error"):return "rpc_error_"+str((v.get("error") or {}).get("code","unknown")),None,rx
        if v.get("result") is None:return "null",None,rx
        return "ok",v,rx
    except Exception as e:return (("http_"+str(e.code)) if getattr(e,"code",None) else type(e).__name__+("_"+type(e.reason).__name__ if hasattr(e,"reason") else "")),None,time.monotonic_ns()
def after_anchor(row,floor):
    """Only newly finalized slots strictly beyond the pre-observation RPC watermark."""
    return isinstance(row,dict) and type(floor) is int and type(row.get("slot")) is int and row["slot"]>floor and row.get("confirmationStatus")=="finalized" and "err" in row and row["err"] is None and isinstance(row.get("signature"),str) and bool(row["signature"])
async def collect(out,mints,seconds=150,cap=80,endpoints=ENDPOINTS):
    if not 30<=seconds<=3600 or not 1<=cap<=600 or not 1<=len(mints)<=2 or len(set(mints))!=len(mints) or not all(key(m) for m in mints):raise ValueError("outside supported bounds")
    out=Path(out);out.mkdir(parents=True,exist_ok=False,mode=0o700);path=out/"session.jsonl";h=path.open("x");os.chmod(path,0o600)
    now=time.monotonic_ns;clock=uuid.uuid4().hex;counts=collections.Counter();proofs={};events=collections.deque();seen=set()
    n=0;limit=asyncio.Semaphore(2);hosts=[p[1] for p in endpoints]
    def write(d):h.write(json.dumps(d,separators=(",",":"),sort_keys=True,allow_nan=False)+"\n")
    async def get(i,method,params):
        nonlocal n
        async with limit:
            if n>=cap:return "budget",None,now()
            n+=1;res=await asyncio.to_thread(rpc,hosts[i%len(hosts)],method,params);status,v,rx=res
            write(dict(k="query",source=hosts[i%len(hosts)],method=method,status=status,t=rx))
            return res
    head=dict(k="start",clock=clock,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=seconds,commitment="HTTP-finalized-prefix-not-WS",lookup_cap=cap)
    write(head)
    try:
        checks=await asyncio.gather(*(get(i,"getSlot",[{"commitment":"finalized"}]) for i in range(len(hosts))))
        anchors=[v["result"] for s,v,_ in checks if s=="ok" and type(v["result"]) is int]
        if not anchors:
            counts["no_finalized_start_watermark"]+=1;return path
        floor=max(anchors);start=now();end=start+seconds*SEC;queue=asyncio.Queue(64)
        write(dict(k="connected",source="HTTP-held-watermark",t=start));write(dict(k="select",clock=clock,t=start,mints=mints,discovered=None,anchor_slot=floor))
        async def watch(mint,index):
            round_=0;last_set=None
            while now()<end and n<cap:
                host=(index+round_)%len(hosts);round_+=1
                status,v,rx=await get(host,"getSignaturesForAddress",[mint,{"limit":16,"commitment":"finalized"}])
                if now()>=end:break
                if status=="ok" and isinstance(v["result"],list):
                    result=v["result"];counts["successful_signature_polls"]+=1
                    # Some Solana venue setups do not mention the mint in every instruction.
                    # Hence this is a sampled observer on the selected address, not completeness.
                    current={r.get("signature") for r in result}
                    if len(result)==16 and last_set is not None and not current.intersection(last_set):counts["polls_without_page_overlap"]+=1
                    last_set=current
                    for row in reversed(result):
                        if not after_anchor(row,floor):continue
                        sig=row.get("signature");ident=(sig,row["slot"],mint)
                        if not sig or ident in seen:continue
                        seen.add(ident);counts["new_after_watermark"]+=1
                        if queue.full():counts["queue_full"]+=1;continue
                        queue.put_nowait((ident,rx,(host+1)%len(hosts)))
                await asyncio.sleep(min(5.,max(0,(end-now())/SEC)))
        async def details():
            while now()<end and n<cap:
                try:(sig,slot,mint),listed,who=await asyncio.wait_for(queue.get(),.4)
                except TimeoutError:continue
                status,d,rxt=await get(who,"getTransaction",[sig,{"commitment":"finalized","encoding":"jsonParsed","maxSupportedTransactionVersion":0}])
                if status!="ok" or now()>=end:counts["detail_unavailable_or_too_late"]+=1;continue
                tx=d["result"];meta=tx.get("meta") or {}
                if slot!=tx.get("slot") or sig!=(tx.get("transaction") or {}).get("signatures",[None])[0] or meta.get("err") is not None:
                    counts["identity_or_result_mismatch"]+=1;continue
                logs=meta.get("logMessages");row=decode(logs)
                if not row or row.get("mint")!=mint:counts["not_single_exact_target_event"]+=1;continue
                dec=now();e=dict(k="raw",clock=clock,sig=sig,slot=slot,rx=rxt,decoded=dec,pub=now(),listed=listed,logs=logs,**row)
                events.append(e);write(e);counts["panel_buy" if e["buy"] else "panel_sell"]+=1
                facts=check(e,d);ready=now();v=dict(k="proof",clock=clock,rx=rxt,ready=ready,pub=now(),slot=slot,sig=sig,mint=mint,
                    source_body_rx=rxt,same_response=True,source="http-poll",evidence_sha256=evidence_digest(d["result"]),**facts)
                v["pub"]=now();proofs[(sig,slot,mint)]=v;write(v);write(dict(k="rpc_evidence",sig=sig,slot=slot,source=hosts[who],body=d))
        tasks=[asyncio.create_task(watch(m,i)) for i,m in enumerate(mints)]+[asyncio.create_task(details()) for _ in range(2)]
        tick=start+15*SEC
        while now()<end and n<cap:
            current=now()
            while tick<=min(current,end-1):
                # Raw HTTP bodies can complete out of order across two requests; do not assume sorted rx.
                active=[e for e in events if e["rx"]>tick-15*SEC];events.clear();events.extend(active)
                for m in mints:write(dict(k="tick",mint=m,t=tick,processed=now(),**window(events,proofs,m,tick,clock)))
                tick+=SEC
            await asyncio.sleep(.2)
        if n>=cap:counts["call_budget_exhausted"]+=1
        await asyncio.gather(*tasks)
        counts["unfetched_at_stop"]+=queue.qsize()
    finally:write(dict(k="end",counts=dict(counts),t=now()));h.close()
    return path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--collect-new-dir",required=True);p.add_argument("--seconds",type=int,default=150);p.add_argument("--cap",type=int,default=80)
    g=p.add_mutually_exclusive_group(required=True);g.add_argument("--mint",action="append");g.add_argument("--reuse-enrollment");a=p.parse_args()
    if a.mint:mints=a.mint
    else:
        with Path(a.reuse_enrollment).open() as f:mints=next((v["mints"] for v in (json.loads(l) for l in f) if v.get("k")=="select"),[])
    path=asyncio.run(collect(a.collect_new_dir,mints,a.seconds,a.cap))
    with path.open() as f:r=summary(json.loads(l) for l in f)
    with path.open("rb") as f:r["local_session_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps(r,sort_keys=True,indent=2));return 2 if not any(v["observed_decision_ticks"] for v in r["per_mint"].values()) or r["tick_replay_mismatches"] else 0
if __name__=="__main__":raise SystemExit(main())
