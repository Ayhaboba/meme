import unittest
from dataclasses import replace

from evaluate_gate import audit, example


class TestTwoHeadGate(unittest.TestCase):
    def setUp(self):
        self.plan, self.scores, self.seen = example()

    def run_audit(self):
        return audit(self.plan, self.scores, self.seen)

    def test_excellent_heads_lose_to_wait_in_zero_recovery(self):
        r = self.run_audit()
        self.assertAlmostEqual(r['brier'], .01)
        self.assertEqual(r['brier_reference'], .1875)
        self.assertEqual(r['conditional_mae_cents'], 0)
        self.assertEqual((r['priced_exits'], r['unknown_exits']), (3, 1))
        self.assertEqual((r['known_pnl_cents'], r['locked_cost_cents'], r['free_cash_cents']), (30, 75, 1955))
        self.assertEqual((r['zero_recovery_vs_wait_cents'], r['principal_recovery_vs_wait_cents']), (-45, 30))
        self.assertIsNone(r['portfolio_pnl_cents'])
        self.assertEqual(r['verdict'], 'NO_GO_ZERO_RECOVERY')
        self.assertIs(r['promote'], False)

    def test_incomplete_or_gappy_window_is_not_a_negative_label(self):
        last = self.seen[-1]
        for change in ({'continuous': False}, {'observed_through': last.ticket.deadline-1}):
            with self.subTest(change):
                self.seen[-1] = replace(last, **change)
                r = self.run_audit()
                self.assertEqual((r['quote_labels'], r['censored_quote_labels'], r['unknown_exits']), (3, 1, 1))
                self.assertEqual(r['locked_cost_cents'], 75)

    def test_quote_without_priced_execution_does_not_make_a_profit(self):
        self.seen[-1] = replace(self.seen[-1], quote_ready=37)
        r = self.run_audit()
        self.assertEqual((r['quote_labels'], r['priced_exits'], r['unknown_exits']), (4, 3, 1))
        self.assertAlmostEqual(r['brier'], .21)
        self.assertIsNone(r['portfolio_pnl_cents'])

    def test_no_unknown_does_not_prove_tradeable_edge(self):
        self.seen[-1] = replace(self.seen[-1], quote_ready=37, closed=38, proceeds=85)
        r = self.run_audit()
        self.assertEqual((r['portfolio_pnl_cents'], r['locked_cost_cents']), (40, 0))
        self.assertEqual(r['verdict'], 'NEEDS_INDEPENDENT_CONTROLS')
        self.assertIs(r['promote'], False)

    def test_locked_but_positive_stress_still_not_whole_account_pnl(self):
        self.seen[0] = replace(self.seen[0], proceeds=185)
        r = self.run_audit()
        self.assertEqual(r['zero_recovery_vs_wait_cents'], 55)
        self.assertEqual(r['verdict'], 'INCONCLUSIVE_UNRESOLVED')
        self.assertIsNone(r['portfolio_pnl_cents'])

    def test_frozen_plan_rejects_dropping_unknown_from_both_heads(self):
        with self.assertRaisesRegex(ValueError, 'cohort'):
            audit(self.plan, self.scores[:-1], self.seen[:-1])

    def test_cannot_compare_changed_stake_deadline_or_action(self):
        last = self.seen[-1]
        for change in ({'cost': 50}, {'deadline': 39}, {'action': 'WAIT'}, {'mint': 'different'}):
            with self.subTest(change):
                self.seen[-1] = replace(last, ticket=replace(last.ticket, **change))
                with self.assertRaisesRegex(ValueError, 'contract mismatch'):
                    self.run_audit()

    def test_rejects_late_forecast_or_quote(self):
        f = self.scores[-1]
        self.scores[-1] = replace(f, asof=f.ticket.decision+1)
        with self.assertRaisesRegex(ValueError, 'clock'):
            self.run_audit()
        self.scores[-1] = f
        self.seen[-1] = replace(self.seen[-1], quote_ready=39)
        with self.assertRaisesRegex(ValueError, 'quote'):
            self.run_audit()

    def test_no_entries_after_unresolved_exit(self):
        self.seen[0] = replace(self.seen[0], quote_ready=None, closed=None, proceeds=None)
        with self.assertRaisesRegex(ValueError, 'occupied'):
            self.run_audit()

    def test_zero_proceeds_is_an_observed_loss_not_an_unknown(self):
        self.seen[-1] = replace(self.seen[-1], quote_ready=37, closed=38, proceeds=0)
        r = self.run_audit()
        self.assertEqual((r['unknown_exits'], r['locked_cost_cents'], r['portfolio_pnl_cents']), (0, 0, -45))

    def test_duplicate_rows_unsupported(self):
        self.seen.append(self.seen[-1])
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            self.run_audit()


if __name__ == '__main__':
    unittest.main()
