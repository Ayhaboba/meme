from dataclasses import replace
import unittest

import numpy as np

from research.marathon_rules.cross_regime import (
    KEYS, MIN_PEERS, RELATIVE, REGIMES, TOKEN, compute, peer_summary, prefix_peer_indices,
)
from research.marathon_rules.test_run import row


class CrossRegimeTests(unittest.TestCase):
    def test_strict_same_second_and_window(self):
        actual=prefix_peer_indices([5,12,22,55,80,80])
        self.assertEqual(actual[-1],(2,4))
        self.assertEqual(actual[-2],actual[-1])

    def test_source_separation_and_no_mint_same_timestamp_use(self):
        a=[row(f'p{i}',t=106+i) for i in range(4)]
        b=row('left',t=115)
        c=replace(row('right',t=115),source='other')
        a.append(b)
        a.append(c)
        both=compute(a)
        self.assertEqual(both[4][2]['peer_count'],MIN_PEERS)
        self.assertEqual(both[5][2],{})
        after=compute(a+[row('same',t=115),row('future',t=118)])
        self.assertEqual(after[4][1:],both[4][1:])

    def test_outcome_label_mutation_does_not_change_predictors(self):
        a=[row(f'p{i}',t=106+i) for i in range(5)]
        baseline=compute(a)[-1][1:]
        alt=[replace(x,net_return=-123.,exit_available=False) for x in a]
        self.assertEqual(compute(alt)[-1][1:],baseline)

    def test_missing_peer_features_are_not_zero_filled(self):
        peers=np.full((4,len(KEYS)),np.nan)
        s=peer_summary(peers,{k:i for i,k in enumerate(KEYS)})
        self.assertTrue(np.isnan(s['mean_flow']))
        self.assertTrue(np.isnan(s['price_positive_share']))
        self.assertEqual(s['peer_count'],4)

    def test_counts_are_unique_family_conditions_not_parameter_sweep(self):
        self.assertEqual(len(REGIMES)*len(TOKEN)+len(RELATIVE),52)
        self.assertEqual(len(RELATIVE),len({x[0] for x in RELATIVE}))

if __name__=='__main__':
    unittest.main()
