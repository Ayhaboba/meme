from types import SimpleNamespace
import unittest

import numpy as np

from research.qrf_entry.run import Forest, quantile, scenario_y, score, weights_at
from research.qrf_entry.costs import no_cost_pnl
from research.sequence_retrain.run import Row
from research.qrf_entry.run import strict_depth


class TestWeights(unittest.TestCase):
    def test_equal_tree_mass_unequal_leaves(self):
        w=weights_at([0,5],[{0:np.array([0])},{5:np.array([1,2,3])}],4)
        np.testing.assert_allclose(w,[.5,1/6,1/6,1/6])
        self.assertEqual(quantile(np.arange(4),w,.5),0.)
        self.assertEqual(quantile(np.arange(4),w,.50001),1.)

    def test_positive_tail_and_win_rate_do_not_imply_expected_profit(self):
        w=np.array([.91,.09])
        y=np.array([.01,-.50])
        s=score(w,y,y,np.array([True,False]),np.array([False,True]))
        self.assertGreater(s['q90_adverse_usd'],0)
        self.assertLess(s['adverse_expected_usd'],0)

    def test_best_contribution_stress_does_not_change_base(self):
        w=np.array([.5,.25,.25])
        y=np.array([.20,-.13,-.13])
        s=score(w,y,y,np.ones(3,bool),np.zeros(3,bool))
        self.assertGreater(s['adverse_expected_usd'],0)
        self.assertLess(s['robust_adverse_score_usd'],0)
        self.assertAlmostEqual(s['ess'],8/3)

    def test_unknown_stress_and_no_fill_fee(self):
        r=SimpleNamespace(status='unknown', entry_extra_cost_usd=.01)
        self.assertEqual(scenario_y(r,.02),-.76)
        r=SimpleNamespace(status='no_fill', no_fill_cost_usd=.01)
        self.assertEqual(scenario_y(r,.02),-.01)
        r=SimpleNamespace(status='closed',net_return=.06)
        self.assertAlmostEqual(scenario_y(r,.02),.03)

    def test_same_second_depth_never_reaches_matching(self):
        from math import log1p
        r=Row('id','m','v','archive_proxy','x',100,
              ((0.,0.,0.,0.,0.,log1p(30.),1.),(0.,0.,0.,0.,0.,log1p(999.),1.)),
              (99,100),None,None,102,'no_fill',None,None,102,0.,0.,999.)
        self.assertAlmostEqual(strict_depth(r).depth_sol,30.)

    def test_constant_marginal_price_still_has_size_impact(self):
        state=(0,None,None,0,20.,.01)
        self.assertLess(no_cost_pnl(state,state,principal=.75,sol_usd=57.75),0)

    def test_forests_transport_all_original_leaf_rows(self):
        def row(j):
            return SimpleNamespace(steps=((float(j%2),),),status='closed',net_return=float(j))
        train=[row(j) for j in range(8)]
        p=dict(trees=4,leaf_min=3,max_depth=1,max_features='sqrt', bootstrap=True,
               seed=8,stress_extra_fraction=.02)
        f=Forest().fit(train,p)
        for mapping in f.maps:
            self.assertListEqual(sorted(np.concatenate(list(mapping.values())).tolist()),list(range(8)))
