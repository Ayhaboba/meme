from dataclasses import replace
import unittest

import numpy as np

from research.marathon_structure import sparse
from research.marathon_structure.test_run import row


class SparseTapeChecks(unittest.TestCase):
    def test_strict_prior_focal_feature_and_quote_depth(self):
        r=row()
        new=(*r.steps,(.7,1.,.7,1.,1e12,8.,1.))
        perturbed=replace(r,steps=new,step_times=(*r.step_times,r.decision_time),net_return=-.5)
        a,b=[sparse.local_table([q]) for q in (r,perturbed)]
        for ix in range(1,len(a)):
            np.testing.assert_equal(a[ix],b[ix])
        self.assertEqual(a[0][0].depth_sol,np.expm1(r.steps[-1][5]))

    def test_zero_occupied_is_missing_not_zero_price(self):
        r=row()
        missing=replace(r,steps=tuple((*q[:6],0.) for q in r.steps))
        a=sparse.local_table([missing])
        self.assertTrue(np.all(np.isnan(a[1])))
        self.assertFalse(sparse.context(a,"open",33.)[0])

    def test_dense_context_is_explicit_predecision_count(self):
        r=row()
        a=sparse.local_table([r])
        self.assertTrue(sparse.context(a,"early",33.)[0])
        self.assertFalse(sparse.context(a,"last_batch",33.)[0])
        other=replace(r,steps=(*r.steps[:-1],(2.,*r.steps[-1][1:])))
        b=sparse.local_table([other])
        self.assertTrue(sparse.context(b,"last_batch",33.)[0])

    def test_peer_quasi_tie_no_same_second_or_later(self):
        past=[row(t=t,id=str(t)) for t in range(100,111)]
        target=row(t=120,id="target")
        jump=replace(row(t=120,id="other"),steps=tuple((*q[:4],-9.,5.,1.) for q in target.steps))
        a=sparse.local_table([*past,target])[1][-1]
        b=sparse.local_table([*past,jump,target,row(t=122)])[1][-2]
        np.testing.assert_equal(a,b)
        self.assertEqual(a[20],-11)

    def test_manifest_distinguishes_32_hypotheses_and_128_replays(self):
        self.assertEqual(len(sparse.SPEC["mechanisms"]),32)
        self.assertEqual(len(sparse.SPEC["context_definition"]),4)
        self.assertTrue(sparse.SPEC["reuse_only"])


if __name__=="__main__":
    unittest.main()
