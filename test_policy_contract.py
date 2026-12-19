import unittest

from research.policy_contract.audit import audit, demo, freeze


class CommonContractTests(unittest.TestCase):
    def test_one_unknown_erases_future_funded_overlap_not_the_original_clock(self):
        r = demo(include_rows=True)
        self.assertEqual((r['scheduled'], r['unmatched'], r['matched_clocks']), (3, 1, 2))
        self.assertEqual(r['funded_overlap'], {'both': 1, 'candidate_only': 0, 'control_only': 1, 'neither': 0})
        self.assertEqual(r['first_asymmetric_clock']['clock'], 15)
        self.assertEqual([(x['candidate_fate'], x['control_fate']) for x in r['matched_rows']],
                         [('unknown_exit', 'no_entry'), ('blocked_unresolved', 'priced')])
        self.assertEqual(r['candidate_account']['known_pnl_usd'], 0)
        self.assertEqual(r['candidate_account']['stress_cash_usd'], 19.25)
        self.assertEqual(r['candidate_account']['unknown_locked_usd'], .75)
        self.assertAlmostEqual(r['control_account']['stress_cash_usd'], 19.90)
        # Under zero-recovery stress the independent contrast is positive even
        # while actual funded cash is lower. These are different denominators.
        self.assertAlmostEqual(r['paired_opportunity_stress_vs_uniform_control']['mean'], .175)

    def test_outcome_change_never_rewrites_schedule_or_prior_fates(self):
        plan = freeze([(10, 'A', ['B', 'C']), (25, 'D', ['E'])])
        outputs = {'A': ('priced', .1), 'B': ('priced', -.1), 'C': ('no_entry', None),
                   'D': ('priced', .2), 'E': ('priced', .1)}
        first = audit(plan, lambda _, m: outputs[m], True)
        outputs['D'] = ('unknown_exit', None)
        second = audit(plan, lambda _, m: outputs[m], True)
        self.assertEqual(first['schedule_sha256'], second['schedule_sha256'])
        self.assertEqual(first['matched_rows'][0], second['matched_rows'][0])
        self.assertEqual(first['funded_overlap'], second['funded_overlap'])  # final fill is after final choice
        self.assertNotEqual(first['candidate_account'], second['candidate_account'])

    def test_whole_pool_not_only_known_marked_alternatives(self):
        plan = freeze([(10, 'A', ['B', 'C'])], seed=2)
        out = {'A': ('no_entry', None), 'B': ('unknown_exit', None), 'C': ('priced', .75)}
        r = audit(plan, lambda t, m: out[m])
        self.assertEqual(r['paired_opportunity_stress_vs_uniform_control']['mean'], 0.)
        self.assertIsNone(r['paired_opportunity_stress_vs_uniform_control']['low'])
        self.assertEqual(plan, freeze([(10, 'A', ['C', 'B'])], seed=2))

    def test_budget_and_position_are_not_the_same_block(self):
        plan = freeze([(i*15, 'A', ['B']) for i in range(28)])
        r = audit(plan, lambda t, m: ('priced', -.75) if m == 'A' else ('no_entry', None), True)
        self.assertEqual(r['funded_overlap']['control_only'], 2)
        self.assertEqual(r['matched_rows'][-1]['candidate_fate'], 'blocked_budget')
        self.assertEqual(r['candidate_account']['unknown_locked_usd'], 0)
        self.assertEqual(r['candidate_account']['cash_blocked'], 2)
        self.assertEqual(r['first_asymmetric_clock']['clock'], 26*15)

    def test_neither_postblock_nor_empty_pool_disappears(self):
        plan = freeze([(15, 'A', ['B']), (30, 'C', ['D']), (45, 'E', [])])
        r = audit(plan, lambda t, m: ('unknown_exit', None) if t == 15 else ('priced', 10.))
        self.assertEqual((r['unmatched'], r['funded_overlap']['neither']), (1, 1))
        self.assertIsNone(r['first_asymmetric_clock'])
        self.assertEqual(r['candidate_account']['known_pnl_usd'], 0)
        def no_quote(t, m):
            self.fail('empty pool must not be priced')
        r = audit(freeze([(10, 'A', [])]), no_quote)
        self.assertEqual(r['candidate_account']['attempts'], 0)
        self.assertIsNone(r['paired_opportunity_stress_vs_uniform_control']['mean'])

    def test_bad_predecision_keys_and_overlapping_clocks_fail_closed(self):
        for slots in ([(0, 'A', ['A'])], [(0, 'A', ['B','B'])], [(0, '', [])],
                      [(0, 'A', [None])], [(True, 'A', [])],
                      [(10, 'A', ['B']), (15, 'C', ['D'])]):
            with self.subTest(slots=slots), self.assertRaises(ValueError):
                freeze(slots)


if __name__ == '__main__':
    unittest.main()
