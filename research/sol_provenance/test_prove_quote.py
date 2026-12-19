import unittest
from prove_quote import ALPHABET, PUMP, USDC, WSOL, ZERO, evidence_digest, proof

def enc(raw):
    n=int.from_bytes(raw,"big")
    s=""
    while n:
        n,i=divmod(n,58);s=ALPHABET[i]+s
    return "1"*(len(raw)-len(raw.lstrip(b"\0")))+s

SIG=enc(bytes(range(64)))
MINT=enc(bytes(range(32)))
CURVE=enc(bytes(range(1,33)))

def swap(quote=WSOL, legacy=False, direction="buy"):
    discr = ("66063d1201daebea" if direction=="buy" else "33e685a4017f83ad") if legacy else ("b817ee6167c5d33d" if direction=="buy" else "5df6823ce7e940b2")
    accounts=[ZERO]*27
    if legacy: accounts[2],accounts[3]=MINT,CURVE
    else: accounts[1],accounts[2],accounts[10]=MINT,quote,CURVE
    return dict(programId=PUMP,accounts=accounts,data=enc(bytes.fromhex(discr)+bytes(16)))

def rpc(instructions,inner=None):
    inner = [] if inner is None else inner
    calls = [ix for ix in instructions+[ix for g in inner for ix in g["instructions"]] if ix.get("programId")==PUMP]
    logs = [x for _ in calls for x in [f"Program {PUMP} invoke [1]",f"Program {PUMP} success"]]
    return {"result":{"slot":11,"meta":{"err":None,"innerInstructions":inner,"logMessages":logs},
        "transaction":{"signatures":[SIG],"message":{"instructions":instructions}}}}

def check(response,side="buy",**kwargs):
    return proof(response,mint=MINT,signature=SIG,slot=11,side=side,**kwargs)

class Proof(unittest.TestCase):
    def test_native_legacy_and_v2(self):
        for i in [swap(),swap(legacy=True)]:
            p=check(rpc([i]));self.assertEqual(p["asset"],"SOL");self.assertFalse(p["sol_asof"])

    def test_misleading_sell_zero_fee(self):
        tx=rpc([swap(USDC,direction="sell")]);tx["result"].update(sol_amount=20,fee=0,ix_name="sell")
        self.assertEqual(check(tx,"sell")["asset"],"USDC")
        self.assertFalse(check(tx,"sell")["sol_asof"])

    def test_cpi_proof(self):
        tx=rpc([{"programId":ZERO}],[{"index":0,"instructions":[swap(USDC)]}])
        self.assertEqual(check(tx)["inner_instruction"],0)
        self.assertEqual(check(tx)["asset"],"USDC")

    def test_missing_trace_and_conflicting_calls(self):
        t=rpc([swap()]);t["result"]["meta"]["innerInstructions"]=None
        self.assertEqual(check(t)["reason"],"incomplete_instruction_trace")
        self.assertEqual(check(rpc([swap(),swap(USDC)]))["reason"],"ambiguous_swap")

    def test_failure_direction_and_identity(self):
        tx=rpc([swap()]);tx["result"]["meta"]["err"]={"InstructionError":[0,"Custom"]}
        self.assertEqual(check(tx)["reason"],"transaction_failed")
        self.assertEqual(check(rpc([swap()]),"sell")["reason"],"direction_mismatch")
        tx=rpc([swap()]);tx["result"]["slot"]=10
        self.assertEqual(check(tx)["reason"],"transaction_identity_mismatch")

    def test_asof_clock(self):
        t=rpc([swap()]);r={"signature":SIG,"slot":11,"clock_id":"stream","observed_ns":10,
                           "evidence_sha256":evidence_digest(t["result"])}
        d={"clock_id":"stream","decision_ns":11}
        self.assertTrue(check(t,receipt=r,decision=d)["sol_asof"])
        for bad in [{"clock_id":"stream","decision_ns":10},{"clock_id":"other","decision_ns":11},None]:
            self.assertFalse(check(t,receipt=r,decision=bad)["sol_asof"])
        self.assertFalse(check(t,receipt=dict(r,slot=9),decision=d)["sol_asof"])
        self.assertFalse(check(rpc([swap(USDC)]),receipt=r,decision=d)["sol_asof"])
        self.assertFalse(check(t,receipt=dict(r,evidence_sha256="wrong"),decision=d)["sol_asof"])

    def test_truncated_or_failed_pump_call(self):
        for log in ["Log truncated", f"Program {PUMP} failed: custom"]:
            tx=rpc([swap()]);tx["result"]["meta"]["logMessages"].append(log)
            self.assertEqual(check(tx)["reason"],"unverified_pump_call_trace")

    def test_no_default_quote_in_v2_account(self):
        self.assertEqual(check(rpc([swap(ZERO)]))["reason"],"invalid_instruction_quote")

if __name__=="__main__":
    unittest.main()
