import unittest
from itertools import product
from research.sol_provenance.prove_quote import PUMP,WSOL,ZERO,ALPHABET,evidence_digest
from .roles import role,bounds,candidate_buy_mints
from .pilot import at_clock, first_hits, ledger, placebo_mask,CFG

def enc(raw):
    n=int.from_bytes(raw,"big");s=""
    while n:n,i=divmod(n,58);s=ALPHABET[i]+s
    return "1"*(len(raw)-len(raw.lstrip(b"\x00")))+s
def pub(i):return enc(bytes([i])*32)
SIG=enc(bytes(range(64)))
M=pub(2);CURVE=pub(3);USER=pub(4);BASE=pub(5);PAYER=pub(6)
def tx(legacy=True,inner=False):
    a=[ZERO]*28
    if legacy:a[2],a[3],a[5],a[6]=M,CURVE,BASE,USER
    else:a[1],a[2],a[10],a[13],a[14]=M,WSOL,CURVE,USER,BASE
    ix=dict(programId=PUMP,accounts=a,data=enc(bytes.fromhex("66063d1201daebea" if legacy else "b817ee6167c5d33d")+bytes(16)))
    msg=dict(accountKeys=[dict(pubkey=k,signer=k in (USER,PAYER)) for k in (PAYER,USER,BASE,M,CURVE)],instructions=[{"programId":ZERO}] if inner else [ix])
    bal=lambda qty:dict(accountIndex=2,mint=M,owner=USER,uiTokenAmount={"amount":str(qty)})
    meta=dict(err=None,logMessages=[f"Program {PUMP} invoke [2]",f"Program {PUMP} success"],
              preBalances=[100]*5,innerInstructions=[dict(index=0,instructions=[ix])] if inner else [],
              preTokenBalances=[bal(1)],postTokenBalances=[bal(200)])
    return dict(result=dict(slot=12,meta=meta,transaction=dict(signatures=[SIG],message=msg)))
def get(x,**kw):return role(x,mint=M,signature=SIG,slot=12,**kw)
def bar(t,i,who):return (t,who,True,.1,30.,.1)
class Decoder(unittest.TestCase):
    def test_exact_payer_is_not_owner_and_asof(self):
        for v in (True,False):
            x=tx(v);r=get(x)
            self.assertEqual(candidate_buy_mints(x),[M]);self.assertEqual((r["payer"],r["user"],r["owner"]),(PAYER,USER,USER))
            self.assertEqual(r["status"],"historical_exact");self.assertFalse(r["asof"])
            ev=dict(signature=SIG,slot=12,evidence_sha256=evidence_digest(x["result"]),observed_ns=12,clock_id="c")
            self.assertTrue(get(x,receipt=ev,decision=dict(decision_ns=13,clock_id="c"))["asof"])
            self.assertFalse(get(x,receipt=ev,decision=dict(decision_ns=12,clock_id="c"))["asof"])
    def test_balance_missing_does_not_imply_zero(self):
        x=tx();meta=x["result"]["meta"];meta["preTokenBalances"]=[]
        self.assertEqual(get(x)["reason"],"unknown_pre_balance")
        meta["preBalances"][2]=0;self.assertEqual(get(x)["status"],"historical_exact")
        meta["postTokenBalances"][0]["uiTokenAmount"]["amount"]="0"
        self.assertEqual(get(x)["status"],"unresolved")
    def test_route_and_owner_are_not_person(self):
        self.assertEqual(get(tx(inner=True))["reason"],"routed_owner_not_admitted")
        x=tx();x["result"]["meta"]["postTokenBalances"][0]["owner"]=PAYER
        self.assertEqual(get(x)["status"],"unresolved")
        x=tx();x["result"]["transaction"]["message"]["accountKeys"][1]["signer"]=False
        self.assertEqual(get(x)["reason"],"user_not_tx_signer")
    def test_slot_mismatch_and_wrong_mint_not_accepted(self):
        x=tx();x["result"]["slot"]=13;self.assertEqual(get(x)["reason"],"transaction_identity_mismatch")
        x=tx();x["result"]["meta"]["postTokenBalances"][0]["mint"]=CURVE
        self.assertEqual(get(x)["status"],"unresolved")
    def test_published_before_decision_and_bound_to_operation(self):
        x=tx();ev=dict(signature=SIG,slot=12,evidence_sha256=evidence_digest(x["result"]),observed_ns=10,clock_id="a")
        ident=(SIG,12,M);e=dict(clock="a",publication_ns=13,checked_role=get(x,receipt=ev,decision=dict(clock_id="a",decision_ns=15)))
        self.assertIsNone(at_clock(e,"a",13,ident));self.assertIsNone(at_clock(e,"b",15,ident))
        self.assertIsNone(at_clock(e,"a",15,(SIG,13,M)));self.assertEqual(at_clock(e,"a",15,ident),USER)
    def test_bounds_sharp_small(self):
        for xs in ([],["A"],[None]*4,["A",None,None],["A","B",None],["A","A","B",None,None]):
            finals=[len(set((xs[i] if xs[i] is not None else j[i]) for i in range(len(xs)))) for j in product("ABCD",repeat=len(xs))]
            self.assertEqual(bounds(xs),(min(finals),max(finals)))
    def test_count_preserves_volume_and_no_cross_mint(self):
        raw=[bar(i,i,w) for i,w in enumerate(["A","B",CFG["suspect"],"B","A","B","A","A","C"],16)]
        rows=list(raw)
        hits,x=first_hits(raw,0,100,placebo_mask(raw,"mint"))
        self.assertEqual(hits["raw"],23);self.assertEqual(hits["masked"],24)
        self.assertEqual(hits["decoded_possible"],23);self.assertIsNone(hits["decoded_guaranteed"]);self.assertEqual(x[-2:],(1,8));self.assertEqual(raw,rows)
        self.assertEqual(len(placebo_mask(raw,"mint")),1);self.assertEqual(placebo_mask(raw,"mint"),placebo_mask(raw,"mint"))
    def test_15_second_left_edge_out(self):
        raw=[bar(5,0,"old")]+[bar(20,0,w) for w in "AABBAAA"]
        self.assertIsNone(first_hits(raw,0,70,set())[0]["raw"])
    def test_asof_bounds_with_merged_stream(self):
        raw=[bar(20,0,w) for w in "ABCCABCA"]
        ids={i:("sig"+str(i),12,"M") for i in range(3)}; evidence={}
        for i,k in ids.items():
            a=dict(signature=k[0],slot=k[1],mint=k[2],status="historical_exact",asof=True,owner="ABC"[i])
            evidence[k]=dict(clock="c",publication_ns=2+i,checked_role=a)
        f=lambda cut:first_hits(raw,0,100,set(),identities=ids,proofs=evidence,decision_clocks={20:("c",cut)})[0]
        self.assertEqual(f(5)["decoded_guaranteed"],20);self.assertIsNone(f(4)["decoded_guaranteed"])
    def test_unknown_does_not_free_capital_and_no_entry_is_not_sell(self):
        dd=[dict(decision_id=str(i),t=t,mint_key="Q"+str(i),reserve_proxy=100.) for i,t in enumerate((16,21,99))]
        obs={"0":{"status":"no_entry","entry":None},"1":{"status":"unknown_exit","entry":24},"2":{"status":"priced","entry":101,"exit":120,"pnl":99.}}
        s=ledger(dd,obs);self.assertEqual(s["counts"]["attempts"],2);self.assertEqual(s["counts"]["busy"],1)
        self.assertEqual((s["free_usd"],s["locked_usd"],s["priced_pnl_usd"]),(999.25,.75,0.))
        self.assertEqual(ledger(dd,obs,23)["locked_usd"],0.)
    def test_one_known_audit_exit(self):
        d=[dict(t=20,decision_id="q",mint_key="m",reserve_proxy=100.)]
        obs={"q":dict(status="priced",entry=23,exit=31,pnl=.25)}
        self.assertEqual(ledger(d,obs)["free_usd"],1000.25)
        self.assertEqual(ledger(d,obs,30)["free_usd"],999.25)
if __name__=="__main__":unittest.main()
