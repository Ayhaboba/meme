import unittest
import numpy as np
from . import evaluation as e


class EvaluationTests(unittest.TestCase):
    def test_exact_pilot_gate(self):
        gates=e.status([1]*38+[0]*1317,[123]*1355,[1]*27+[0]*979)
        self.assertEqual(gates['use_status'],'pilot_only')
        self.assertEqual(gates['confidence_status'],'low_confidence')
        self.assertEqual(gates['calibration_status'],'weak')
        self.assertEqual(gates['test_days'],1)
        self.assertIsNone(gates['day_block_ci'])
        self.assertFalse(gates['ranking_allowed'])

    def test_one_day_never_bootstraps_even_with_enough_positives(self):
        labels=np.array([1]*120+[0]*120)
        scores=np.array([.6]*120+[.4]*120)
        self.assertIsNone(e.day_block_ci(labels,scores,scores,[123]*240,seed=1))

    def test_top10_includes_ties_with_uniform_boundary_mass(self):
        r=e.precision_recall_at_tenth([1,1]+[0]*18,[1]+[.5]*2+[0]*17)
        self.assertEqual(r['selection_k'],2)
        self.assertEqual(r['precision'],.75)
        self.assertEqual(r['recall'],.75)
        self.assertEqual(r['ties_at_cutoff'],2)
        self.assertAlmostEqual(r['prevalence'],.1)

    def test_top10_constant_equals_prevalence(self):
        r=e.precision_recall_at_tenth([0,1,1,0,0],[.5]*5)
        self.assertAlmostEqual(r['precision'],r['prevalence'])
        self.assertAlmostEqual(r['recall'],1/5)

    def test_test_and_confirmation_are_separate(self):
        labels=[1]*100+[0]*100
        days=[d*86_400_000 for d in range(5) for _ in range(40)]
        gates=e.status(labels,days,[1]*50+[0]*50)
        self.assertEqual(gates['use_status'],'external_validation_pending')
        self.assertFalse(gates['ranking_allowed'])
        self.assertFalse(gates['live_allowed'])

    def test_independent_blocks_defined_only_when_both_gates_met(self):
        labels=np.tile(np.array([1]*20+[0]*20),5)
        rank=np.tile(np.array([.8]*20+[.2]*20),5)
        days=[d*86_400_000 for d in range(5) for _ in range(40)]
        r=e.day_block_ci(labels,rank,rank,days,seed=11)
        self.assertEqual((r['utc_days'],r['resamples'],r['accepted']),(5,1000,1000))
        self.assertEqual(r['ap'],[1.,1.])
