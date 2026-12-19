"""Counterexamples to claims about chronological archive replays."""
import math
import unittest
from dataclasses import replace

from research.marathon_validation.audit import (
    changed_future_labels, digest_ids, exact_draw_audit, null_bank, strict_depth, support
)
from research.sequence_retrain.run import Row, features, run_account


def opportunity(id="x", time=100, status="closed", depth=45., return_=.1,
                with_future_depth=False, cost=0.):
    occupied=(math.log1p(5), 1., .5, 1., 0., math.log1p(30), 1)
    missing=(0.,0.,0.,0.,0.,0.,0)
    future=(2.,1.,.5,1.,0.,math.log1p(80),1)
    steps=(occupied,missing,future) if with_future_depth else (occupied,missing)
    times=(time-2,time-1,time) if with_future_depth else (time-2,time-1)
    return Row(id,id,"PumpfunSOL","archive_proxy","archive_fixture",time,steps,times,
        return_ if status=="closed" else None,
        True if status=="closed" else False if status=="unknown" else None,
        time+10,status,time+2 if status!="no_fill" else None,time+8 if status=="closed" else None,
        time+10,cost if status!="no_fill" else 0.,cost if status=="no_fill" else 0.,depth)


class NegativeControls(unittest.TestCase):
    def test_strict_depth_ignores_empty_and_equal_buckets(self):
        r=opportunity(with_future_depth=True)
        self.assertAlmostEqual(strict_depth(r),30.)
        self.assertIsNone(strict_depth(replace(r, steps=r.steps[1:], step_times=r.step_times[1:])))

    def test_labels_cannot_change_existing_features_and_match_key(self):
        a=opportunity(status="closed")
        b=changed_future_labels(a)
        self.assertNotEqual(a.net_return,b.net_return)
        self.assertNotEqual(a.label_ready_time,b.label_ready_time)
        self.assertEqual(list(features(a)),list(features(b)))
        self.assertEqual(a.matches(),b.matches())

    def test_wait_and_census_cannot_win_a_random_comparison(self):
        r=opportunity()
        self.assertEqual(exact_draw_audit([r],set())["reason"],"no_signals")
        z=exact_draw_audit([r],{r.id})
        self.assertEqual(z["reason"],"no_alternatives")
        self.assertIsNone(z["paths"])
        self.assertTrue(support([r,opportunity(id="y")],{r.id})["has_alternatives"])

    def test_unknown_principal_is_locked_not_realised(self):
        r=opportunity(status="unknown",cost=.01)
        s=opportunity(id="later",time=130)
        a=run_account([r,s],{r.id,s.id})
        self.assertAlmostEqual(a["free_usd"],19.24)
        self.assertAlmostEqual(a["stress_zero_recovery_net_usd"],-.76)
        self.assertEqual(a["priced_pnl_usd"],0.)
        self.assertEqual(a["locked_principal_usd"],.75)
        self.assertEqual(a["counts"]["busy"],1)

    def test_no_fill_has_cost_busy_window_but_not_fake_purchase(self):
        r=opportunity(status="no_fill",cost=.01)
        s=opportunity(id="at-deadline",time=110)
        a=run_account([r,s],{r.id,s.id})
        self.assertAlmostEqual(a["free_usd"],19.99)
        self.assertEqual(a["counts"]["busy"],1)
        self.assertEqual(a["counts"]["buys"],0)
        self.assertEqual(a["locked_principal_usd"],0.)

    def test_cost_stress_applies_once_to_priced_close(self):
        r=opportunity()
        a=run_account([r],{r.id})
        b=run_account([r],{r.id},.02)
        self.assertAlmostEqual(a["free_usd"]-b["free_usd"],.015)

    def test_preserve_equal_second_ambiguity_when_selecting_random_controls(self):
        a=opportunity()
        b=opportunity(id="same",time=108)
        self.assertEqual(run_account([a,b],{a.id,b.id})["counts"]["busy"],1)

    def test_deterministic_null_has_separate_reference_and_bank_draws(self):
        rows=[opportunity(id=str(i),time=100+i,return_=(i/100)-.1) for i in range(10)]
        spec={"min_stratum":5,"each_stratum":1,"random_seed":5,"uniform_reference":20,
              "reference_quantile":.95,"bank_replications":3,"bank_size":4}
        a=null_bank(rows,spec)
        self.assertEqual(a,null_bank(rows,spec))
        self.assertEqual(a["n_random_paths"],32)
        self.assertEqual(a["signals_per_path"],1)
        self.assertEqual(digest_ids({"b","a"}),digest_ids({"a","b"}))


if __name__=="__main__":
    unittest.main()
