from dataclasses import replace
import math
import unittest

import numpy as np

from research.marathon_structure import run as studies
from research.sequence_retrain.run import Row, run_account


def row(t=10,status="closed",id="x",net=.1):
    return Row(id=id,mint=id,venue="p",tier="archive_proxy",source="fixed",decision_time=t,
               steps=tuple((.7,1.,.6,1.,q,3.8,o) for q,o in ((.1,1.),(.2,0),(.3,1),(.4,1))),
               step_times=(t-4,t-3,t-2,t-1),net_return=net if status=="closed" else None,
               exit_available=True if status=="closed" else None,label_ready_time=t+6,status=status,
               entry_time=t+2 if status!="no_fill" else None,exit_time=t+6 if status=="closed" else None,
               deadline_time=t+6,entry_extra_cost_usd=0.,no_fill_cost_usd=0.,depth_sol=1000.)


class StructureResearch(unittest.TestCase):
    def test_frozen_multiplicity(self):
        self.assertEqual(len(studies.MECHANISMS),25)
        self.assertEqual(len(studies.CONTEXTS),4)
        self.assertEqual(studies.PROTOCOL["adverse_drag_fraction"],.02)

    def test_outcome_and_recorded_depth_do_not_change_feature(self):
        r=row()
        result=studies.phase_features(r)
        perturbed=studies.phase_features(replace(r,net_return=-.8,depth_sol=1.))
        for a,b in zip(result,perturbed,strict=True):
            np.testing.assert_equal(a,b)

    def test_same_second_and_gap_values_do_not_change_price_feature(self):
        r=row()
        gap=list(r.steps[1]); gap[4]=1e9
        perturbed=replace(r,steps=(r.steps[0],tuple(gap),*r.steps[2:],(.7,1.,.7,1.,-1e9,3.5,1.)),
                           step_times=(*r.step_times,r.decision_time))
        a,_,momentum,_,_,_=studies.phase_features(r)
        b,_,modified_momentum,_,_,_=studies.phase_features(perturbed)
        self.assertAlmostEqual(momentum,modified_momentum)
        np.testing.assert_equal(a,b)

    def test_peer_exact_timestamp_and_future_are_excluded(self):
        older=[row(t,id=str(i)) for i,t in enumerate(range(50,90))]
        target=row(97,id="target")
        duplicate=replace(row(97,id="same"),steps=tuple((*q[:4],50*q[4],*q[5:]) for q in target.steps))
        following=row(100,id="follow")
        allowed=studies.feature_table([*older,target])[1][-1]
        rows=studies.feature_table([*older,duplicate,target,following])
        np.testing.assert_equal(allowed,rows[1][-2])

    def test_peers_past_guard(self):
        r=row()
        table=studies.feature_table([r])
        self.assertFalse(studies.make_mask("quiet_peer",table,(.1,10.))[0])
        self.assertTrue(studies.make_mask("deep_path",table,(.1,10.))[0])
        self.assertLess(table[0][0].depth_sol,100.)

    def test_order_ambiguity_fails_closed_at_execution_not_signal(self):
        earlier=row(10,id="a")
        later=row(20,id="b")
        rows=[earlier,later]
        flags={"a":(False,True),"b":(False,False)}
        safe=studies.conservative_order_rows(rows,flags)
        out=run_account(safe,{"a","b"})
        self.assertEqual(out["counts"]["signals"],2)
        self.assertEqual(out["counts"]["attempts"],1)
        self.assertEqual(out["counts"]["unknown"],1)
        self.assertEqual(out["free_usd"],19.25)

    def test_ledger_gate_never_promotes_early_proxy(self):
        rows=[row(10,id="a",net=2.),row(20,id="b")]
        no=studies.evaluate(rows,set(),np.ones(2,bool),{"a":(False,False),"b":(False,False)},41,5)
        self.assertIsNone(no["matched_random"])
        yes=studies.evaluate(rows,{"a"},np.ones(2,bool),{"a":(False,False),"b":(False,False)},41,5)
        self.assertTrue(yes["matched_strict"])
        self.assertEqual(yes["without_best_free_usd"],20.)
        self.assertFalse(yes["passes_archive_screen_only"])
        self.assertFalse(yes["promotion"])


if __name__=="__main__":
    unittest.main()
