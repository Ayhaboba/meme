from dataclasses import replace
import unittest

import numpy as np

from research.marathon_rules.sequential import (
    RULES, cusum, feature_set, ordinal, primitives, rank_change, schmitt)
from research.marathon_rules.test_run import row


def dense_row():
    r=row()
    rr=np.array([0., .1, .2, .15, .16, .01, .08, .02, .22, .18, .24, .26, .20, .30])
    steps=tuple((.5,.4,(k%5)/4.,.5,float(p),3.+k/100.,1.) for k,p in enumerate(rr))
    return replace(r,steps=steps,step_times=tuple(range(86,100)))


class SequentialTests(unittest.TestCase):
    def test_tabular_cusum_retreat_and_reset(self):
        p,n=cusum(np.array([1.,1.,-2.,1.]))
        np.testing.assert_array_equal(p,[.5,1.,0.,.5])
        np.testing.assert_array_equal(n,[0.,0.,1.5,0.])

    def test_schmitt_mild_moves_hold_prior_state(self):
        np.testing.assert_array_equal(schmitt([0.,1.,.1,-.4,-1.,-.1,1.]),[0,1,1,1,-1,-1,1])

    def test_nonunique_ordinal_motifs_are_not_invented(self):
        self.assertEqual(ordinal([1.,1.,2.,3.]),[None,(0,1,2)])

    def test_change_boundary_precedes_terminal_values(self):
        k,delta,vl,vr,score=rank_change(np.array([0.,0.,0.,6.,6.,6.]))
        self.assertEqual((k,delta,vl,vr,score),(3,6.,0.,0.,1.))

    def test_stale_features_never_see_original_last_three_buckets(self):
        r=dense_row()
        old,_=feature_set(r,3)
        latest,_=feature_set(r,0)
        changed=list(r.steps)
        changed[-1]=(.1,2.,0.,0.,100.,4.,1.)
        s=replace(r,steps=tuple(changed))
        self.assertEqual(feature_set(s,3)[0],old)
        self.assertNotEqual(feature_set(s,0)[0]['p_positive_cusum'],latest['p_positive_cusum'])
        self.assertLess(max(primitives(s,6)[0]),s.decision_time-6)

    def test_future_and_malformed_rejected(self):
        r=dense_row()
        with self.assertRaisesRegex(ValueError,'noncausal'):
            feature_set(replace(r,step_times=(*r.step_times[:-1],100)),0)

    def test_price_family_count_without_stale_control_relabel(self):
        keys={name for name,_,_ in RULES}
        self.assertEqual(len(keys),48)
        self.assertEqual(set(feature_set(dense_row(),0)[0]),keys)

if __name__=='__main__':
    unittest.main()
