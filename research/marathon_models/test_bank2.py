from __future__ import annotations

from dataclasses import replace
import unittest

import numpy as np

from research.marathon_models import alternatives as A, outcome as O
from research.marathon_models.models import sequence
from research.marathon_models.test_models import row


class AlternativeTests(unittest.TestCase):
    def test_survival_clock_conditional_on_bought(self):
        r=row()
        success=replace(r,exit_time=r.entry_time+5,label_ready_time=r.entry_time+5)
        pending=row(1,"unknown")
        unknown=replace(pending,label_ready_time=pending.entry_time+8)
        d,yes=O.person_period([success,unknown],[5,6,7,8])
        self.assertEqual(list(d),[5,8])
        self.assertEqual(list(yes),[True,False])
        self.assertRaisesRegex(ValueError,"observed entry",O.person_period,[row(2,"no_fill")],[5,6,7,8])
        self.assertRaisesRegex(ValueError,"matures before",O.person_period,[pending],[5,6,7,8])
        self.assertRaisesRegex(ValueError,"outside frozen",O.person_period,[r],[5,6,7,8])

    def test_product_limit(self):
        p=O.survival_product([[.5,.5],[0.,0.],[0.,1.]])
        np.testing.assert_allclose(p,[.75,0,1.],atol=1e-13)
        self.assertRaises(ValueError,O.survival_product,[[1.5]])
        self.assertRaises(ValueError,O.survival_product,[[np.nan]])

    def test_ordinal_link_on_binary_labels_preserves_probability_range(self):
        x=np.linspace(-2,2,200)[:,None]
        y=(x[:,0]>0).astype(float)
        f=A.ordinal(x,y,x)
        self.assertTrue(np.all((f>=0)&(f<=1)))
        self.assertGreater(f[-1],f[0])

    def test_expectile_lower_than_mean_on_toy_rarewin(self):
        x=np.zeros((200,1))
        z=np.r_[np.full(190,-.15),np.full(10,4.)]
        q=A.student_expectile("lower_expectile",x,z,x[:1])[0]
        self.assertLess(q,z.mean())

    def test_model_shapes_prior_only(self):
        z=sequence([row(i) for i in range(10)])
        f,g=A.latent_hmm(z,z[:3])
        self.assertEqual(f.shape,(10,9))
        np.testing.assert_allclose(f[:3],g,atol=1e-10)
        np.testing.assert_allclose(g[:,0:3].sum(1),[1.]*3,atol=1e-10)
        self.assertEqual(A.kalman(z).shape,(10,6))
        f,g=A.reservoir(z,z[:3],12)
        np.testing.assert_allclose(f[:3],g,atol=1e-10)

    def test_deep_sets_prefers_no_hidden_order(self):
        try:
            import torch
            from research.marathon_models.advanced_neural import Alternative
        except ModuleNotFoundError:
            self.skipTest("optional torch")
        rng=np.random.default_rng(42)
        z=rng.uniform(size=(3,16,7)).astype(np.float32)
        z[:,:,6]=z[:,:,6]>.35
        enc=Alternative("deep_sets")
        with torch.no_grad():
            a=enc(torch.from_numpy(z))
            b=enc(torch.from_numpy(z[:,rng.permutation(16),:]))
        self.assertTrue(torch.allclose(a,b,atol=1e-7))

if __name__=="__main__":
    unittest.main()
