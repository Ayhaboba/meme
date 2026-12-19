import json, tempfile, unittest
from pathlib import Path
from . import stream as s
from .audit import audit
from .test_roles import M, SIG, USER, tx
from research.sol_provenance.prove_quote import PUMP,evidence_digest
from .pilot import CFG
import base64,struct
C="one-observer"
def e(i,owner,delta=0):
    return dict(k="raw",clock=C,sig="s"+str(i),slot=i,mint=M,rx=s.SEC+i+delta,decoded=s.SEC+20+i+delta,pub=s.SEC+40+i+delta,buy=True,raw_user=owner)
def role_rows(E,stamp=None):
    return {(r["sig"],r["slot"],M):dict(k="proof",clock=C,sig=r["sig"],slot=r["slot"],mint=M,
        rx=r["pub"]+1,ready=r["pub"]+2,pub=stamp or r["pub"]+3,native=True,strict_owner=r["raw_user"]) for r in E}
class Forward(unittest.TestCase):
    def setUp(self):self.rows=[e(i,x) for i,x in enumerate(["A","B",CFG["suspect"],"B","A","B","A","A"])]
    def test_http_does_not_import_past_as_pending_trades(self):
        from .http_live import after_anchor
        ok=dict(signature="S",slot=11,err=None,confirmationStatus="finalized")
        self.assertTrue(after_anchor(ok,10))
        for x in (dict(ok,slot=10),dict(ok,slot=9),dict(ok,slot=None),dict(ok,err={"failed":1}),dict(ok,confirmationStatus="confirmed"),{k:v for k,v in ok.items() if k!="err"}):
            self.assertFalse(after_anchor(x,10))
    def test_mask_retains_all_ops_and_unknown_is_not_failed(self):
        z=s.window(self.rows,{},M,2*s.SEC,C);self.assertEqual(z["possible_ops"],8)
        self.assertTrue(z["raw"] and z["decoded_upper"]);self.assertFalse(z["masked"] or z["decoded_lower"])
        self.assertEqual((z["lo"],z["hi"]),(0,8))
    def test_min_proven_support(self):
        p=role_rows(self.rows);z=s.window(self.rows,p,M,2*s.SEC,C)
        self.assertEqual((z["lo"],z["hi"]),(3,3));self.assertTrue(z["decoded_lower"])
        p[("s0",0,M)]["strict_owner"]=None;self.assertTrue(s.window(self.rows,p,M,2*s.SEC,C)["decoded_lower"])
    def test_foreign_clock_and_cutoff_do_not_backfill(self):
        for stamp in (2*s.SEC,3*s.SEC):
            p=role_rows(self.rows,stamp);self.assertFalse(s.window(self.rows,p,M,2*s.SEC,C)["decoded_lower"])
        p=role_rows(self.rows);p[("s2",2,M)]["clock"]="after-restart"
        self.assertFalse(s.window(self.rows,p,M,2*s.SEC,C)["decoded_lower"])
    def test_same_http_body_not_second_arrival(self):
        p=role_rows(self.rows)
        for q,r in zip(p.values(),self.rows):q.update(rx=r["rx"],same_response=True)
        self.assertTrue(s.window(self.rows,p,M,2*s.SEC,C)["decoded_lower"])
        p[("s2",2,M)]["rx"]+=1;self.assertFalse(s.window(self.rows,p,M,2*s.SEC,C)["decoded_lower"])
    def test_negative_denomination_excluded(self):
        p=role_rows(self.rows);p[("s2",2,M)].update(native=False,non_native=True)
        z=s.window(self.rows,p,M,2*s.SEC,C);self.assertEqual(z["possible_ops"],7);self.assertFalse(z["decoded_upper"])
    def test_unclosed_ledger_not_reported_as_completed(self):
        r=s.summary([dict(k="start",clock=C,commitment="fake",seconds=30,utc="test"), dict(k="select",clock=C,t=0,mints=[M])])
        self.assertEqual(r["status"],"OPEN_OR_TRUNCATED_PREFIX")
    def test_event_on_left_edge_excluded(self):
        z=s.window(self.rows,{},M,16*s.SEC,C);self.assertEqual(z["possible_ops"],7)
    def test_evidence_can_be_recomputed_and_tamper_detected(self):
        t=tx();logs=[f"Program {PUMP} invoke [1]","Program data: "+base64.b64encode(s.TAG+struct.pack("<32sQQ?32sqQQQQ",
                 bytes([2])*32,10,20,True,bytes([4])*32,123,30,40,50,60)).decode(),f"Program {PUMP} success"]
        t["result"]["meta"]["logMessages"]=logs
        e0=dict(self.rows[0],**s.decode(logs),logs=logs);e0.update(sig=SIG,slot=12)
        q=dict(k="proof",clock=C,sig=SIG,slot=12,mint=M,rx=e0["pub"]+1,ready=e0["pub"]+2,
               pub=e0["pub"]+3,evidence_sha256=evidence_digest(t["result"]),**s.check(e0,t))
        doc=dict(k="rpc_evidence",body=t,source="fixture",sig=SIG,slot=12)
        rows=[dict(k="start",clock=C,utc="test",commitment="fixture",seconds=30),dict(k="select",clock=C,t=0,mints=[M]),
              e0,q,doc,dict(k="end",t=20*s.SEC,counts={})]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"s";write=lambda:path.write_text("".join(json.dumps(z)+"\n" for z in rows))
            write();r=audit(path);self.assertEqual(r["transaction_evidence_audit"]["verification_errors"],0)
            q["strict_owner"]="fabricated";write();self.assertEqual(audit(path)["transaction_evidence_audit"]["verification_errors"],1)
