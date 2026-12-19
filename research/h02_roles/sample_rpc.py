"""Small read-only decoder smoke test; saves raw responses ONLY to a local new directory."""
import argparse,collections,datetime,hashlib,json,time,urllib.request
from pathlib import Path
from .roles import PUMP,candidate_buy_mints,role
CFG=json.loads(Path(__file__).with_name("protocol.json").read_text())
HOSTS=("https://api.mainnet-beta.solana.com","https://solana-rpc.publicnode.com")
def request(host,method,params):
    data=json.dumps(dict(jsonrpc="2.0",id=1,method=method,params=params)).encode()
    req=urllib.request.Request(host,data=data,headers={"Content-Type":"application/json","User-Agent":"meme-h02-research/1"})
    with urllib.request.urlopen(req,timeout=4) as f:d=json.load(f)
    if "error" in d:raise ValueError("RPC error "+str(d["error"].get("code")))
    return d
def capture(out):
    target=Path(out);target.mkdir(exist_ok=False,parents=True)
    records={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"groups":{}}
    for group,addr in (("program",PUMP),("suspect",CFG["suspect"])):
        g=records["groups"][group]={"discovery":[],"sample":[]}
        for host in HOSTS:
            try: sigs=request(host,"getSignaturesForAddress",[addr,{"commitment":"finalized","limit":12}])["result"]
            except Exception as exc:g["discovery"].append([host,type(exc).__name__]);continue
            g["discovery"].append([host,len(sigs)]);break
        else:continue
        for row in sigs[:12]:
            sig=row["signature"]; slot=row["slot"]; rec={"signature":sig,"slot":slot,"status":"failed_onchain" if row["err"] is not None else "not_fetched"};g["sample"].append(rec)
            if row["err"] is not None:continue
            for source in (host,)+tuple(s for s in HOSTS if s!=host):
                try:
                    d=request(source,"getTransaction",[sig,{"commitment":"finalized","encoding":"jsonParsed","maxSupportedTransactionVersion":0}])
                    if not d.get("result"):continue
                except Exception:continue
                if d["result"].get("slot")!=slot or d["result"]["transaction"]["signatures"][0]!=sig:continue
                rec.update(status="fetched",response=d,source=source);break
            time.sleep(.45)
    p=target/"sample.json";p.write_text(json.dumps(records,sort_keys=True));return p
def summarize(path):
    data=json.loads(Path(path).read_text());result={}
    for group,g in data["groups"].items():
        c=collections.Counter(); layouts=collections.Counter(); reasons=collections.Counter()
        for tx in g["sample"]:
            c["planned_signature"]+=1;c[tx["status"]]+=1
            if tx["status"]!="fetched":continue
            rpc=tx["response"];mints=candidate_buy_mints(rpc)
            if not mints:c["no_supported_candidate_buy"]+=1
            for m in mints:
                roleinfo=role(rpc,mint=m,signature=tx["signature"],slot=tx["slot"])
                c["candidate_buy"]+=1
                layouts[str((roleinfo["layout"],roleinfo["route"]))]+=1;reasons[roleinfo["reason"]]+=1
                if roleinfo["owner"] is not None and roleinfo["user"] is not None:
                    c["owner_and_program_user_observed"]+=1
                    c["source_subject_is_program_user"]+=int(roleinfo["user"]==CFG["suspect"])
                    c["source_subject_is_credited_owner"]+=int(roleinfo["owner"]==CFG["suspect"])
                    c["source_subject_is_payer"]+=int(roleinfo["payer"]==CFG["suspect"])
                    c["source_subject_is_transaction_signer"]+=int(CFG["suspect"] in roleinfo["signers"])
                if roleinfo["status"]=="historical_exact":
                    c["historical_exact"]+=1;c["historical_payer_equals_owner"]+=int(roleinfo["payer"]==roleinfo["owner"]);c["historical_payer_differs_owner"]+=int(roleinfo["payer"]!=roleinfo["owner"])
                if roleinfo["asof"]:c["historically_asof"]+=1
        result[group]=dict(counts=c,layout_route=layouts,reasons=reasons,discovery=g["discovery"])
    return dict(local_sample_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),utc=data["utc"],groups=result)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument("--collect-new-dir");g.add_argument("--local-sample");args=p.parse_args()
    print(json.dumps(summarize(capture(args.collect_new_dir) if args.collect_new_dir else args.local_sample),sort_keys=True,indent=2))
