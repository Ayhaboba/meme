from collections import Counter
import unittest
import numpy as np
from .pilot import AGE, PLAN, make_features, select, epoch


def row(t, index, kind='swap', sol=-1., price=1.):
    return ('mint', t, kind, str(index), sol, -1 if sol>0 else 1, price, 1, index)


class PrefixTest(unittest.TestCase):
    def setUp(self):
        self.b = epoch('2025-01-15')
        self.original = [row(self.b, 0, 'mint&swap'), row(self.b+4, 1, sol=1., price=2.)]

    def test_future_and_migration_fields_not_features(self):
        baseline = make_features(self.original, self.b, Counter())
        x = self.original + [row(self.b+AGE, 2, price=500)]
        np.testing.assert_array_equal(make_features(x, self.b, Counter()), baseline)
        for t in (self.b+1000, self.b+2000):
            res = select({'mint': x}, {'mint':(self.b,t,'c')}, {'mint':'high'}, Counter())
            np.testing.assert_array_equal(res['train'][0][3], baseline)

    def test_duplicate_and_ambiguous_order(self):
        a = Counter()
        baseline = make_features(self.original, self.b, Counter())
        x = self.original+[self.original[-1]]
        np.testing.assert_array_equal(make_features(x, self.b, a), baseline)
        self.assertEqual(a['exact_duplicate_prefix_trade'],1)
        self.assertIsNone(make_features(x+[row(self.b+5,1)],self.b,a))
        self.assertEqual(a['ambiguous_order_mints'],1)

    def test_never_anchor_missing_creation(self):
        a = Counter()
        self.assertIsNone(make_features(self.original[1:], self.b, a))
        self.assertEqual(a['no_observed_creation_mints'], 1)

    def test_no_training_before_target_window_ends(self):
        train_cutoff = epoch(PLAN['split']['train_before_utc'])
        a = Counter()
        out = select({'mint': self.original},
                     {'mint':(self.b,train_cutoff-5,'c')},
                     {'mint':'high'}, a)
        self.assertFalse(out)
        self.assertEqual(a['purged_immature_train'],1)

    def test_migration_within_prefix_excludes(self):
        a = Counter()
        out = select({'mint': self.original},
                     {'mint':(self.b,self.b+12,'c')},
                     {'mint':'high'}, a)
        self.assertFalse(out)
        self.assertEqual(a['already_migrated_mints'],1)


if __name__ == '__main__':
    unittest.main()
