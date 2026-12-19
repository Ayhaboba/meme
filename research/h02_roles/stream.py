"""H02 active-mint prospective ledger: read-only, one shared local monotonic clock, no order endpoint."""
import argparse,asyncio,base64,collections,datetime,hashlib,json,math,os,struct,time,uuid
from pathlib import Path
from urllib.request import Request,urlopen
from websockets.asyncio.client import connect
from feed import PROGRAM,TAG,address,WSOL
from research.causal_clock.live import complete_trace
from research.sol_provenance.prove_quote import proof,evidence_digest
from .roles import role
from .pilot import CFG
SEC=10**9
ENDPOINTS=(("wss://api.mainnet-beta.solana.com","https://api.mainnet-beta.solana.com"),
           ("wss://solana-rpc.publicnode.com","https://solana-rpc.publicnode.com"))
TICK=("raw","masked","decoded_lower","decoded_upper","credited_owner_sensitivity")
def digest(a):return hashlib.sha256(json.dumps(a,separators=(",",":"),sort_keys=True).encode()).hexdigest()
def decode(logs):
    """Provisional TradeEvent only. Do not infer native denomination from this alone."""
    if not isinstance(logs,list) or not all(isinstance(s,str) for s in logs) or not complete_trace(logs):return None
    stack=[];rows=[]
    for line in logs:
        p=line.split()
        if len(p)>=4 and p[0]=="Program" and p[2]=="invoke":stack.append(p[1]);continue
        if len(p)>=3 and p[0]=="Program" and p[2]=="success":stack.pop();continue
        if not stack or stack[-1]!=PROGRAM or not line.startswith("Program data: "):continue
        try:
            b=base64.b64decode(line[14:],validate=True)
            if b[:8]!=TAG:continue
            m,a,q,side,u,bt,vs,vt,rs,rt=struct.unpack_from("<32sQQ?32sqQQQQ",b,8)
            # IDL order virtual SOL, virtual tokens, real SOL, real tokens. No dollar price or unit inferred.
            if min(a,q,vs,vt)<=0:return None
            rows.append(dict(mint=address(m),raw_user=address(u),buy=side,event_time=bt,amount_raw=a,
                             token_raw=q,virtual_quote_raw=vs,virtual_token_raw=vt,real_quote_raw=rs,real_token_raw=rt))
        except (ValueError,TypeError,struct.error):return None
    return rows[0] if len(rows)==1 else None
def sample_request(endpoint,sig,timeout):
    payload=dict(jsonrpc="2.0",id=1,method="getTransaction",params=[sig,dict(encoding="jsonParsed",commitment="finalized",maxSupportedTransactionVersion=0)])
    req=Request(endpoint,json.dumps(payload).encode(),headers={"Content-Type":"application/json","User-Agent":"meme-h02-prospective/1"})
    try:
        with urlopen(req,timeout=timeout) as f:
            if f.geturl()!=endpoint:return "redirect_denied",None
            raw=f.read(4*1024**2+1);rx=time.monotonic_ns()
        if len(raw)>4*1024**2:return "oversize",None
        v=json.loads(raw)
        if v.get("id")!=1 or v.get("error"):return "rpc_error_"+str((v.get("error") or {}).get("code","unknown")),None
        if not isinstance(v.get("result"),dict):return "not_available",None
        return "ok",(rx,v)
    except Exception as e:return type(e).__name__,None
def check(e,doc):
    if doc.get("result",{}).get("meta",{}).get("logMessages")!=e["logs"]:
        return {"role_reason":"changed_or_incomplete_trace","native":False}
    key=dict(signature=e["sig"],slot=e["slot"],mint=e["mint"])
    pricing=proof(doc,side="buy" if e["buy"] else "sell",**key)
    native=pricing.get("asset")=="SOL";non_native=pricing.get("asset") in ("USDC","other")
    out=dict(native=native,non_native=non_native,role_reason=pricing["reason"],layout=pricing.get("instruction"),
             outer=pricing.get("outer_instruction"),inner=pricing.get("inner_instruction"),checked_user=None,
             credited_owner=None,strict_owner=None,payer=None,signers=[])
    if not native or not e["buy"]:return out
    r=role(doc,**key);out.update(role_reason=r["reason"],route=r["route"],payer=r["payer"],signers=r["signers"])
    if r.get("user")!=e["raw_user"]:return dict(out,role_reason="WS_user_and_RPC_user_differ")
    out.update(checked_user=r["user"],credited_owner=r["owner"])
    if r["status"]=="historical_exact":out["strict_owner"]=r["owner"]
    return out
def window(events,proofs,mint,t,clock):
    ev=[e for e in events if e["clock"]==clock and e["mint"]==mint and t-15*SEC<e["rx"]<t and e["rx"]<=e["decoded"]<=e["pub"]<t]
    known=set();acct=set();unresolved=0;native_ops=0;raw=set();native_known_buy=0;max_ops=0
    for e in ev:
        q=proofs.get((e["sig"],e["slot"],mint)) or {}
        same=q.get("same_response") is True
        valid=q.get("clock")==clock and (q.get("sig"),q.get("slot"),q.get("mint"))==(e["sig"],e["slot"],mint) and ((q["rx"]==e["rx"] and e["pub"]<=q["ready"]) if same else
                                          (e["pub"]<=q["rx"]<=q["ready"])) and q["ready"]<=q["pub"]<t
        if not valid:q={}
        if q.get("non_native"):continue
        max_ops+=1;native_ops+=int(bool(q.get("native")))
        if not e["buy"]:continue
        raw.add(e["raw_user"])
        if q.get("native"):native_known_buy+=1
        if q.get("credited_owner"):acct.add(q["credited_owner"])
        if q.get("strict_owner"):known.add(q["strict_owner"])
        else:unresolved+=1
    lo=max(len(known),int(native_known_buy>0));upper=len(known)+unresolved
    return dict(raw=max_ops>=8 and len(raw)>=3,masked=max_ops>=8 and len(raw-{CFG["suspect"]})>=3,
       decoded_lower=native_ops>=8 and lo>=3,decoded_upper=max_ops>=8 and upper>=3,
       credited_owner_sensitivity=native_ops>=8 and len(acct)>=3,possible_ops=max_ops,proven_native_ops=native_ops,
       raw_n=len(raw),masked_n=len(raw-{CFG["suspect"]}),lo=lo,hi=upper,confirmed_direct_owner_ids=len(known),
       confirmed_credited_accounts=len(acct),unresolved_buy=unresolved)
def summary(records):
    """Streaming read; only currently useful observations and per-mint aggregates held in memory."""
    it=iter(records);head=next(it);clock=head["clock"];ev=collections.deque();proofs={};snap=collections.Counter()
    selected=[];diag=collections.Counter();sites=collections.Counter();reasons=collections.Counter()
    route=collections.Counter();origin={};models={};ticks=0;mismatch=0;lat=collections.Counter()
    totals=collections.Counter();connected=None;actual_end=None;last_tick=None;last_event=None
    for v in it:
        k=v.get("k")
        if k=="connected":connected=v["t"]
        elif k=="select":
            selected=v["mints"];origin=v
            for m in selected:
                models[m]={b:{"ticks":0,"first_s":None} for b in TICK}
                models[m].update(observed_decision_ticks=0,raw_possible_but_unidentified_ticks=0,
                    max_proven_native_ops_in_window=0,max_distinct_strict_buyers=0,max_observed_ops_in_window=0)
        elif k=="raw":ev.append(v);totals["raw_target_events"]+=1;last_event=v["pub"]
        elif k=="proof":
            proofs[(v["sig"],v["slot"],v["mint"])]=v;reasons[v["role_reason"]]+=1
            totals["evidence_responses"]+=1;totals["proven_native"]+=int(bool(v.get("native")))
            totals["direct_owner"]+=int(bool(v.get("strict_owner")));totals["credited_owner_witnesses"]+=int(bool(v.get("credited_owner")))
            if v.get("native"):route[str((v.get("layout"),v.get("route")))]+=1
            e=next((x for x in reversed(ev) if (x["sig"],x["slot"],x["mint"])==(v["sig"],v["slot"],v["mint"])),None)
            if e and v.get("native"):
                for h in (1,3,10,15):
                    if v["pub"]-e["rx"]<=h*SEC:lat[str(h)]+=1
        elif k=="query":sites[(v["source"],v["status"])]+=1
        elif k=="tick":
            c=models[v["mint"]];ticks+=1;last_tick=v["t"];c["observed_decision_ticks"]+=1
            cutoff=v["t"]-15*SEC
            while ev and ev[0]["rx"]<=cutoff:ev.popleft()
            if len(proofs)>64:
                active={(e["sig"],e["slot"],e["mint"]) for e in ev}
                for x in list(proofs):
                    if x not in active:del proofs[x]
            calc=window(ev,proofs,v["mint"],v["t"],clock);mismatch+=sum(calc[x]!=v[x] for x in calc)
            for name in TICK:
                if v[name]:
                    d=c[name];d["ticks"]+=1
                    if d["first_s"] is None:d["first_s"]=round((v["t"]-origin["t"])/SEC,3)
            c["raw_possible_but_unidentified_ticks"]+=int(v["raw"] and v["decoded_upper"] and not v["decoded_lower"])
            c["max_proven_native_ops_in_window"]=max(c["max_proven_native_ops_in_window"],v["proven_native_ops"])
            c["max_observed_ops_in_window"]=max(c["max_observed_ops_in_window"],v["possible_ops"])
            c["max_distinct_strict_buyers"]=max(c["max_distinct_strict_buyers"],v["confirmed_direct_owner_ids"])
        elif k=="end":diag.update(v["counts"]);actual_end=v["t"]
    span=lambda a,b:round((b-a)/SEC,3) if a is not None and b is not None else None
    return dict(session_start_utc=head["utc"],commitment=head["commitment"],requested_seconds=head["seconds"],
      observed_span_through_last_tick_seconds=span(origin.get("t"),last_tick),last_event_from_enrollment_seconds=span(origin.get("t"),last_event),
      session_span_including_drain_seconds=span(connected,actual_end),scope="only received single-swap notifications; no bound on unobserved full market",
      discovered_distinct=origin.get("discovered"),selected=len(selected),per_mint={str(i+1):models[m] for i,m in enumerate(selected)},
      **{k:totals[k] for k in ("raw_target_events","evidence_responses","proven_native","direct_owner","credited_owner_witnesses")},
      native_proof_published_within_s_from_raw_receipt={str(h):lat[str(h)] for h in (1,3,10,15)},
      layout_route=dict(route),calls={str(k):n for k,n in sites.items()},reasons=dict(reasons),counts=dict(diag),
      status="OPEN_OR_TRUNCATED_PREFIX" if actual_end is None else ("NO_DECISION_TICKS" if not ticks else ("PARTIAL_INTERRUPTED" if diag["capture_interrupted"] else "RECORDED_PREFIX")),
      tick_replay_mismatches=mismatch,net_model="NOT_SCORED: no independent dated cohorts and no prospective priced labels/verified executable exits in this role collector")
async def subscribe(ws,targets,commitment):
    pending=set(range(1,len(targets)+1));handles=set()
    for i,ident in enumerate(targets,1):
        await ws.send(json.dumps(dict(jsonrpc="2.0",id=i,method="logsSubscribe",params=[{"mentions":[ident]},{"commitment":commitment}])))
    while pending:
        ack=json.loads(await asyncio.wait_for(ws.recv(),12))
        if ack.get("id") not in pending:continue
        if not isinstance(ack.get("result"),int):raise ValueError("no_ack")
        handles.add(ack["result"]);pending.remove(ack["id"])
    return handles

async def blind_discovery(commitment,endpoints):
    stats=collections.Counter()
    for wss,_ in endpoints:
        obs=collections.Counter();seen=set()
        try:
            async with connect(wss,open_timeout=12,close_timeout=1,max_size=4*1024**2,max_queue=64) as ws:
                handles=await subscribe(ws,[PROGRAM],commitment);end=time.monotonic()+12
                while time.monotonic()<end:
                    try:msg=await asyncio.wait_for(ws.recv(),max(.01,min(.4,end-time.monotonic())))
                    except TimeoutError:continue
                    params=json.loads(msg).get("params",{});r=params.get("result",{});v=r.get("value",{});sig=v.get("signature")
                    if params.get("subscription") not in handles or not sig or sig in seen or v.get("err") is not None:continue
                    seen.add(sig);row=decode(v.get("logs"));stats["discovery_seen"]+=1
                    if row:obs[row["mint"]]+=1
                return [m for m,n in sorted(obs.items(),key=lambda z:(-z[1],z[0])) if n>=2][:2],len(obs),stats
        except Exception as exc:stats["discovery_"+type(exc).__name__]+=1
    return [],0,stats

async def collect(out,seconds,commitment,endpoints=ENDPOINTS,limit=80,mints=()):
    if not 30<=seconds<=86400 or not 1<=limit<=15000 or len(mints)>2:raise ValueError("out of supported bounds")
    out=Path(out);out.mkdir(parents=True,exist_ok=False,mode=0o700)
    clock=uuid.uuid4().hex;clock_ns=time.monotonic_ns
    diag=collections.Counter();seen={};events=collections.deque();proofs={};selected=None
    inflight=set();calls=0;last=0;end=None;start=None;next_tick=None
    log=out/"session.jsonl";h=log.open("x");os.chmod(log,0o600)
    def write(d):h.write(json.dumps(d,ensure_ascii=True,separators=(",",":"),allow_nan=False)+"\n")
    header={"k":"start","clock":clock,"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"seconds":seconds,"commitment":commitment,"lookup_cap":limit}
    write(header)
    async def lookup(e,host_index):
        host=endpoints[host_index][1];status,response=await asyncio.to_thread(sample_request,host,e["sig"],4)
        write(dict(k="query",source=host,status=status))
        if not response:return
        rpcrx,doc=response;c=check(e,doc);ready=clock_ns();ident=(e["sig"],e["slot"],e["mint"])
        v=dict(k="proof",clock=clock,rx=rpcrx,ready=ready,pub=clock_ns(),submitted=e["pub"],slot=e["slot"],sig=e["sig"],mint=e["mint"],
               evidence_sha256=evidence_digest(doc["result"]),**c)
        # Publication on this event loop is not backdated to RPC receipt or WS receipt.
        v["pub"]=clock_ns();proofs[ident]=v;write(v)
        write(dict(k="rpc_evidence",sig=e["sig"],slot=e["slot"],source=host,body=doc))
    try:
        if mints:selected=list(mints);distinct=None
        else:
            selected,distinct,st=await blind_discovery(commitment,endpoints);diag.update(st)
        if not selected:diag["no_enrolled_mints"]+=1
        for wss,_ in (endpoints if selected else ()):
            try:
                async with connect(wss,open_timeout=12,close_timeout=1,max_size=4*1024**2,max_queue=64) as ws:
                    handles=await subscribe(ws,selected,commitment)
                    diag["ack"]+=1;start=clock_ns();end=start+seconds*SEC;next_tick=start+15*SEC
                    write(dict(k="connected",source=wss,t=start));write(dict(k="select",clock=clock,t=start,mints=selected,discovered=distinct))
                    while True:
                        t=clock_ns()
                        while next_tick<=min(t,end-1):
                            cutoff=next_tick-15*SEC
                            while events and events[0]["rx"]<=cutoff:events.popleft()
                            if len(proofs)>64:
                                live={(e["sig"],e["slot"],e["mint"]) for e in events}
                                for ident in list(proofs):
                                    if ident not in live:del proofs[ident]
                            for mint in selected:
                                w=window(events,proofs,mint,next_tick,clock)
                                write(dict(k="tick",mint=mint,t=next_tick,processed=clock_ns(),**w))
                            next_tick+=SEC
                        if t>=end:break
                        if len(seen)>=200000:diag["safe_session_bound"]+=1;break
                        try:msg=await asyncio.wait_for(ws.recv(),.25)
                        except TimeoutError:continue
                        rx=clock_ns();diag["notifications"]+=1
                        try:
                            par=json.loads(msg)["params"]
                            if par["subscription"] not in handles:continue
                            r=par["result"];slot=r["context"]["slot"];v=r["value"];sig=v["signature"]
                            if v["err"] is not None:diag["failed_tx"]+=1;continue
                            if sig in seen:
                                diag["duplicate_notification" if seen[sig]==slot else "fork_signature_new_slot"]+=1;continue
                            seen[sig]=slot;derived=decode(v["logs"]);dec=clock_ns()
                            if derived is None:diag["not_single_parsable_pump_event"]+=1;continue
                            m=derived["mint"]
                        except (KeyError,ValueError,TypeError,struct.error):diag["malformed"]+=1;continue
                        if m not in selected:continue
                        e=dict(k="raw",clock=clock,sig=sig,slot=slot,rx=rx,decoded=dec,pub=clock_ns(),logs=v["logs"],**derived)
                        events.append(e);write(e);diag["panel_buy" if e["buy"] else "panel_sell"]+=1
                        if calls>=limit or len(inflight)>=2 or (rx-last)<SEC//2:
                            diag["unqueried_budget_or_busy"]+=1;continue
                        task=asyncio.create_task(lookup(e,calls%len(endpoints)));calls+=1;last=rx;inflight.add(task)
                        def finished(j):
                            inflight.discard(j)
                            if not j.cancelled() and j.exception() is not None:diag["proof_worker_failure"]+=1
                        task.add_done_callback(finished)
                    break
            except Exception as exc:
                diag["transport_"+type(exc).__name__]+=1
                if start is not None:diag["capture_interrupted"]+=1;break
        if inflight:await asyncio.gather(*list(inflight),return_exceptions=True)
    finally:
        write(dict(k="end",counts=dict(diag),t=clock_ns()));h.close()
    return log
def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument("--collect-new-dir");g.add_argument("--replay")
    p.add_argument("--seconds",type=int,default=180);p.add_argument("--lookup-cap",type=int,default=80);p.add_argument("--commitment",choices=["confirmed","finalized"],default="finalized")
    p.add_argument("--mint",action="append",default=[]);p.add_argument("--reuse-enrollment",help="Local prior session; use ONLY first enrollment record (no outcomes)");a=p.parse_args()
    if a.reuse_enrollment:
        if a.mint:p.error("choose either explicit mints or earlier enrollment")
        with Path(a.reuse_enrollment).open() as f:
            a.mint=next((v["mints"] for v in (json.loads(l) for l in f) if v.get("k")=="select"),[])
        if not a.mint:p.error("earlier session has no panel")

    if a.mint:
        from feed import validate_mint
        if len(set(a.mint))!=len(a.mint):p.error("duplicate mint")
        for m in a.mint:validate_mint(m)
    path=Path(a.replay) if a.replay else asyncio.run(collect(a.collect_new_dir,a.seconds,a.commitment,limit=a.lookup_cap,mints=a.mint))
    with path.open() as f:r=summary(json.loads(l) for l in f)
    with path.open("rb") as f:r["local_session_sha256"]=hashlib.file_digest(f,"sha256").hexdigest()
    print(json.dumps(r,sort_keys=True,indent=2));return 2 if not any(v["observed_decision_ticks"] for v in r["per_mint"].values()) or r["tick_replay_mismatches"] else 0
if __name__=="__main__":raise SystemExit(main())
