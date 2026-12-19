from __future__ import annotations

import math
from types import SimpleNamespace
import unittest

import numpy as np

from research.marathon_models import models as M
from research.marathon_models import run as R
from research.sequence_retrain.run import Row


def row(n=0, status="closed", net=.35):
    t=100+n*20
    # Deliberately absurd serialized reserve; matched comparator must discard it.
    steps=((.7,.3,.2,.3,-.05,math.log1p(40),1.), (.7,.3,.7,.7,.05,math.log1p(42),1.))
    return Row(id=f"id{n}",mint=f"mint{n}",venue="pumpfun_sol_archive_tag",tier="archive_proxy",
               source="fixture",decision_time=t,steps=steps,step_times=(t-3,t-1),
               net_return=net if status=="closed" else None,
               exit_available=True if status=="closed" else False if status=="unknown" else None,
               label_ready_time=t+6,status=status,entry_time=t+2 if status!="no_fill" else None,
               exit_time=t+6 if status=="closed" else None, deadline_time=t+8,entry_extra_cost_usd=.01,
               no_fill_cost_usd=.005,depth_sol=1000.)


class StudyTests(unittest.TestCase):
    def test_strict_clock_and_missing_bucket(self):
        r=row()
        x=M.sequence([r])
        self.assertEqual(x.shape,(1,16,7))
        self.assertEqual(list(x[0,-3:,6]),[1,0,1])
        rr=R.replace(r,step_times=(r.decision_time-1,r.decision_time))
        self.assertRaisesRegex(ValueError,"same-second",M.sequence,[rr])
        self.assertAlmostEqual(M.prior_depth(r),42.)

    def test_duplicate_and_hidden_bad_buckets(self):
        r=row()
        rr=R.replace(r,step_times=(r.decision_time-1,r.decision_time-1))
        self.assertRaisesRegex(ValueError,"duplicate",M.sequence,[rr])
        rr=R.replace(r,steps=(tuple((*r.steps[0][:6],0.)),r.steps[1]))
        self.assertRaisesRegex(ValueError,"missing bins",M.sequence,[rr])

    def test_censoring_and_fees(self):
        then=[row(),row(1,"unknown"),row(2,"no_fill")]
        y=R.targets(then,.02)
        self.assertAlmostEqual(y[0,2],.75*(.35-.02))
        self.assertEqual(y[0,1],1.)
        self.assertAlmostEqual(y[1,2],-.76)
        self.assertTrue(np.isnan(y[1,0]))
        self.assertEqual(y[1,1],0.)
        self.assertAlmostEqual(y[2,2],-.005)
        self.assertTrue(np.isnan(y[2,1]))
        # At minimum full-ready clock equality is forbidden, never backdated.
        y=R.targets(then,.02,cutoff=then[0].label_ready_time)
        self.assertTrue(np.isnan(y).all())

    def test_survival_only_does_not_authorize(self):
        rs=[row(i) for i in range(4)]
        p=[[.3,.99,-.01],[.3,.90,.02],[.3,.74,.02],[0.,.99,.1]]
        self.assertEqual(R.preliminary(rs,p),{"id1"})
        self.assertEqual(R.preliminary(rs,p,decision_capable=False),set())

    def test_cannot_arm_undiversified_win(self):
        rs=[row(i) for i in range(10)]
        self.assertFalse(R.armed(R.simul(rs,{"id0"},12,7,.02)))
        self.assertFalse(R.armed(R.simul(rs,{r.id for r in rs},12,7,.02)))
        plan=R.simul([row(),row(1,"unknown"),row(2),row(3)],{"id0","id1","id2"},8,7,.02)
        self.assertEqual(plan["base"]["locked_principal_usd"],.75)
        self.assertEqual(plan["base"]["counts"]["priced_exits"],1)
        self.assertEqual(plan["base"]["counts"]["busy"],1)
        self.assertFalse(R.armed(plan))

    def test_representations_and_distribution_heads(self):
        rows=[row(i) for i in range(180)]
        x=M.sequence(rows)
        x[:, -1, 0]=np.linspace(.1,2,180)
        y=np.stack([np.linspace(-.75,1,180), (np.arange(180)%3==0).astype(float),
                    np.linspace(-.2,.19,180)],axis=1)
        y[::3,0]=np.nan
        for name in ("constant_mean","knn","markov_state2","ordinal_gaussian_nb","random_temporal_conv","hierarchical_bins"):
            p,_=M.predictions(name,x,y,x[:9],37201)
            self.assertEqual(p.shape,(9,3),name)
            self.assertTrue(np.isfinite(p).all(),name)
            self.assertTrue(((p[:,1]>=0)&(p[:,1]<=1)).all(),name)

    def test_normalization_uses_training_only(self):
        tr=np.arange(20).reshape(10,2).astype(float)
        _, z1=M.standardize(tr,np.array([[5.,8.]]))
        _, z2=M.standardize(tr,np.array([[5.,8.],[500.,-800.]]))
        np.testing.assert_array_equal(z1[0],z2[0])

    def test_wait_has_no_comparator_and_no_hypothetical_fill(self):
        out=R.simul([row(i) for i in range(2)],set(),16,7,.02)
        self.assertIsNone(out["matched_random"])
        self.assertFalse(out["fully_matched_nonempty"])
        self.assertEqual(out["base"]["free_usd"],20.0)
        self.assertEqual(out["base"]["counts"]["buys"],0)


if __name__=="__main__":
    unittest.main()
