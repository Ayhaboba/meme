import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from research.holdout_gate import gate as g
from research.holdout_gate.checks import example, screen, demo, paired_lower, one, STAKE
from research.holdout_gate.quality import evidence, AUG17_PRIOR

C = "a"*32
def quality_input():
    key="exact-revision"
    stamp=lambda n:[C,n]
    return {"planned_windows":2,"window_ids_independently_reconciled":[0,1],
            "scheduled_decision_ids":["WAIT","reject","buy"],"all_decision_ids_with_disposition":["reject","WAIT","buy"],
            "inventory_source":"independent_finalized_inventory","independent_inventory_anchored_both_ends":True,
            "all_admitted_revision_ids":[key],"audited_revisions":{key:{"quote_id":key,"origin":"live_ws","path":"queued",
            "received":stamp(1),"decoded":stamp(2),"proof_ready":stamp(3),"published":stamp(4),
            "decision":stamp(5),"verified_for":key,"asset_proof_for":key,"asset":"native_SOL",
            "proof_source":"independent_pump_instruction","cost_capacity_for":key,
            "cost_capacity_status":"exact_prestate_fullsize_all_costs"}}}

class Preflight(unittest.TestCase):
    def test_pinned_cli_rejects_without_touching_market(self):
        actual=g.bounded_blob
        with patch.object(g,"bounded_blob",wraps=actual) as read, redirect_stdout(io.StringIO()) as f:
            self.assertEqual(g.main(["check"]),2)
        out=json.loads(f.getvalue())
        self.assertEqual(read.call_count,3)
        self.assertEqual(out["economic_verdict"],"NOT_EVALUATED")
        self.assertFalse(out["open_outcomes"])
        self.assertEqual(out["time_support"]["distinct_reserved_dates"],1)
        self.assertEqual(out["time_support"]["fresh_dates_needed_for_confirmation"],5)
    def test_zero_receipt_metadata_even_with_full_minute_count(self):
        self.assertFalse(any(evidence(AUG17_PRIOR).values()))
    def test_complete_metadata_is_not_authority_to_unseal(self):
        x=g.gate("synthetic_registration",evidence(quality_input()))
        self.assertEqual(x["preflight"],"METADATA_CHECKS_SATISFIED"); self.assertFalse(x["open_outcomes"])
        self.assertEqual(g.gate(None,evidence(quality_input()))["blockers"],["no_committed_candidate_and_rules"])
    def test_late_missing_decode_queue_or_wrong_clock(self):
        for field,value in (("proof_ready",[C,5]),("decoded",None),("published",[C,6]),("received",["b"*32,1])):
            with self.subTest(field=field):
                m=quality_input(); m["audited_revisions"]["exact-revision"][field]=value
                self.assertFalse(evidence(m)[g.EVIDENCE[1]])
    def test_independent_currency_not_trade_column(self):
        for field,value in (("proof_source","sol_amount"),("asset_proof_for","other"),("asset","USDC")):
            m=quality_input(); m["audited_revisions"]["exact-revision"][field]=value
            self.assertFalse(evidence(m)[g.EVIDENCE[2]])
    def test_every_revision_full_denominator_bounds_and_terminal_anchor(self):
        for field,value in (("window_ids_independently_reconciled",[0,0]),("all_decision_ids_with_disposition",["buy","WAIT"]),
                            ("independent_inventory_anchored_both_ends",False)):
            m=quality_input(); m[field]=value
            self.assertFalse(evidence(m)[g.EVIDENCE[0]])
        m=quality_input(); m["all_admitted_revision_ids"].append("missing")
        self.assertFalse(evidence(m)[g.EVIDENCE[1]])
        m=quality_input(); m["audited_revisions"]["exact-revision"]["cost_capacity_status"]="chart_price"
        self.assertFalse(evidence(m)[g.EVIDENCE[3]])
    def test_bad_metadata_errors_fail_closed(self):
        with patch.object(g,"AUDITS",{next(iter(g.AUDITS)):"00"*32}),redirect_stdout(io.StringIO()) as f:
            self.assertEqual(g.main([]),2)
        self.assertEqual(json.loads(f.getvalue())["preflight"],"INVALID_METADATA")
    def test_reject_mutable_ref_untracked_and_traversal(self):
        with self.assertRaises(ValueError): g.revision("main")
        for p in ("/etc/passwd","unknown-gate-file.py","../study_chordia.py","./study_chordia.py","research"):
            with self.subTest(name=p), self.assertRaises(ValueError): g.blob_oid(g.BASE,p)
    def test_commit_registration_and_mutation(self):
        # Local sandbox only. Use known files and two ordinary git commits, never the holdout.
        with tempfile.TemporaryDirectory() as d,patch.object(g,"REPO",Path(d)):
            root=Path(d)
            def git(*args):
                return subprocess.check_output(["git","-C",d,"-c","user.name=Fixture","-c","user.email=fixture@example.invalid",*args]).decode().strip()
            git("init","-q")
            for n in ("candidate.py","rule.json","controls.py","fees.py","dev.md"):
                (root/n).write_text("{}\n")
            git("add","."); git("commit","-qm","fixture")
            source=git("rev-parse","HEAD"); files=dict(zip(g.ROLES,("candidate.py","rule.json","controls.py","fees.py","dev.md","RULE_ONLY")))
            with self.assertRaises(ValueError): g.draft(source,{**files,"weights":"missing.npz"})
            trial=g.draft(source,files)
            name="research/holdout_gate/registrations/test.json"; file=root/name; file.parent.mkdir(parents=True)
            file.write_text(json.dumps(trial)); git("add",name); git("commit","-qm","freeze")
            ref=git("rev-parse","HEAD"); self.assertEqual(g.verified_registration(ref,name),trial["registration_sha256"])
            trial["artifacts"]["rules"]["blob"]="0"*40
            file.write_text(json.dumps(trial)); git("add",name); git("commit","-qm","edits")
            with self.assertRaises(ValueError): g.verified_registration(git("rev-parse","HEAD"),name)
            self.assertEqual(g.verified_registration(ref,name),g.draft(source,files)["registration_sha256"])
    def test_duplicate_json_keys(self):
        with self.assertRaises(ValueError): g.readjson('{"a":1,"a":2}')

class EconomicFixtures(unittest.TestCase):
    def test_base_and_adverse_both_required_real_promotion_never(self):
        d=demo(); self.assertTrue(d["positive_fixture"]["pass_both"])
        out=d["locked_fixture"]
        self.assertFalse(out["pass_both"]); self.assertFalse(out["promote"])
        a=out["scenarios"]["adverse"]
        self.assertGreater(a["priced_net_microUSD"],0); self.assertLess(a["zero_recovery_net_microUSD"],0)
        self.assertEqual(a["locked_principal_microUSD"],STAKE); self.assertEqual(a["decision"],"FAIL_ECONOMIC_SCREEN")
    def test_no_match_no_profit_verdict(self):
        sc=example()["base"]; out=one(replace(sc,proposals=4000))
        self.assertEqual(out["decision"],"INSUFFICIENT_EVIDENCE")
    def test_one_date_not_confirmation(self):
        sc=example()["base"]
        squash=lambda a:replace(a,day_cash_changes=(sum(a.day_cash_changes),))
        out=one(replace(sc,dates=sc.dates[:1],candidate=squash(sc.candidate),fixed=squash(sc.fixed),
                        random_paths=tuple(map(squash,sc.random_paths))))
        self.assertIn("insufficient_fresh_dates",out["reasons"])
    def test_controls_dont_win_by_writing_off_unknown(self):
        sc=example()["base"]; a=sc.fixed
        uncertain=replace(a,unknown=1,day_cash_changes=(*a.day_cash_changes[:-1],a.day_cash_changes[-1]-STAKE))
        self.assertIn("unbounded_unpriced_control",one(replace(sc,fixed=uncertain))["reasons"])
    def test_winner_or_noisy_days_fail(self):
        sc=example()["base"]
        self.assertIn("not_robust_without_best_vs_WAIT",one(replace(sc,best_priced_gain=sc.candidate.known_net))["reasons"])
        a=replace(sc.candidate,day_cash_changes=(-900000,300000,300000,300000,300000))
        self.assertIn("nonpositive_block_lower_vs_WAIT",one(replace(sc,candidate=a))["reasons"])
    def test_bad_order_control_count_funnel_and_unreconciled_cash(self):
        s=example()["base"]
        for bad in (replace(s,dates=s.dates[::-1]),replace(s,random_paths=s.random_paths[:2]),
                    replace(s,candidate=replace(s.candidate,unknown=2)),
                    replace(s,candidate=replace(s.candidate,known_net=42))):
            with self.assertRaises(ValueError): one(bad)
    def test_frozen_cohort_not_scenario_specific(self):
        s=example(); s["adverse"]=replace(s["adverse"],matched=s["base"].matched-1)
        with self.assertRaises(ValueError): screen(s)
    def test_block_interval_reproducible(self):
        self.assertEqual(paired_lower((3000,3000,3000,3000,3000),2),3000)

if __name__=="__main__":
    unittest.main()
