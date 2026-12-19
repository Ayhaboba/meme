"""Contract checks for the research launch-survival heads."""
import unittest
from research.launch_survival import pilot as p


def trade(t, price=1):
    return (t, t//400, (0, 0), 'buy', 1., price)


class LaunchSurvivalTests(unittest.TestCase):
    def test_features_do_not_consume_future(self):
        r = [trade(12010),trade(59010, 2)]
        self.assertEqual(p.feature_vector(r,0),p.feature_vector(r+[trade(60000,1000),trade(1200000,2000)],0))

    def test_growth_requires_fresh_reference(self):
        rows=[trade(49999),trade(1200000,2)]
        self.assertEqual(p.targets(rows,0),(1,None,'no_reference_price'))

    def test_nonobserved_is_not_negative_growth(self):
        self.assertEqual(p.targets([trade(59999)],0),(0,None,'no_outcome_price'))

    def test_uses_fixed_time_not_peak(self):
        rows=[trade(59000,2),trade(1180000,2000),trade(1199999,1),trade(1200001,2000)]
        self.assertEqual(p.targets(rows,0),(1,0,None))

    def test_boundary_purges_crossing_labels(self):
        for boundary in p.BOUNDS[1:]:
            self.assertIsNotNone(p.split_for(boundary-p.C))
            self.assertIsNone(p.split_for(boundary-p.C+1))

    def test_source_mask_and_native(self):
        self.assertTrue(p.covered(0,60000,set(range(57))))
        self.assertFalse(p.covered(0,60000,set(range(56))))
        self.assertFalse(p.valid_native_create({'vs':30}))
        self.assertFalse(p.valid_native_create({'vs':30,'quote':'other'}))
        self.assertTrue(p.valid_native_create({'vs':30,'quote':None}))
