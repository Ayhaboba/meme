from dataclasses import replace
import unittest

from research.bank1000 import models
from research.marathon_models import run as mb
from research.sequence_retrain import run as harness


def row(i=1, **kwargs):
    r=harness.Row(id=str(i),mint=str(i),venue="v",tier="archive_proxy",source="z",
                  decision_time=i,steps=((0.,0.,0.,0.,0.,0.,1.),),step_times=(i-1,),
                  net_return=.10,exit_available=True,label_ready_time=i+1,
                  status="closed",entry_time=i,exit_time=i+1,deadline_time=i+1,
                  entry_extra_cost_usd=0.,no_fill_cost_usd=0.,depth_sol=30.)
    return replace(r, **kwargs)


class SizedBankTests(unittest.TestCase):
    def test_scaled_account(self):
        with models.execution_settings(37.5):
            out=harness.run_account([row()],{"1"},.02)
            self.assertAlmostEqual(out["free_usd"],1003.)
            self.assertAlmostEqual(out["priced_pnl_usd"],3.)
            self.assertEqual(harness.run_account([row()],set())["free_usd"],1000.)
        self.assertEqual(harness.INITIAL_USD,20.)
        self.assertEqual(harness.LOT_USD,.75)
        self.assertIsNot(mb.armed, models.sized_armed)

    def test_unknown_stays_locked_despite_balance(self):
        a=row(status="unknown",net_return=None,exit_available=False,exit_time=None,entry_extra_cost_usd=.01)
        with models.execution_settings(37.50):
            out=harness.run_account([a,row(10)],{"1","10"})
        self.assertEqual(out["free_usd"],962.49)
        self.assertEqual(out["locked_principal_usd"],37.50)
        self.assertEqual(out["counts"]["busy"],1)
        self.assertEqual(out["priced_pnl_usd"],0.)

    def test_gate_compares_1000_not_20(self):
        # Even if the priced leg has favorable arithmetic, free cash below
        # WAIT must not pass the scaled gate.
        spec=dict(fully_matched_nonempty=True,wait_free_usd=1000.,
                  base=dict(free_usd=998.),
                  adverse=dict(counts=dict(priced_exits=3,unknown=0),
                               free_usd=999.,without_best_priced_pnl_usd=1.),
                  matched_random=dict(base=dict(free_usd_median=994.),
                                      adverse=dict(free_usd_median=994.)))
        self.assertFalse(models.sized_armed(spec))
        spec["adverse"]["free_usd"]=1001.
        self.assertTrue(models.sized_armed(spec))

    def test_uniform_control_has_sized_cash_and_stress(self):
        with models.execution_settings(37.5):
            out=mb.simul([row(),row(10)],{"1"},12,777,.02)
        self.assertTrue(out["fully_matched_nonempty"])
        self.assertAlmostEqual(out["matched_random"]["base"]["free_usd_median"],1003.75)
        self.assertAlmostEqual(out["matched_random"]["adverse"]["free_usd_median"],1003.)


if __name__=="__main__":
    unittest.main()
