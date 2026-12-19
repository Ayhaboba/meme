import copy
import unittest
from study_acceptance import audit, unique


def ledger(signals=10, unknown=1, known=.50):
    bought, missed = 3, 1
    locked, fee = .75 * unknown, .01 * unknown
    cash = 20 + known - locked - fee
    return dict(signals=signals, attempts=bought+missed, no_entry=missed,
                blocked_position=signals-bought-missed, blocked_budget=0,
                buys=bought, priced=bought-unknown, unknown=unknown,
                cash=cash, known=known, locked_principal=locked,
                unknown_entry_network=fee, stress=cash-20)


def fixture():
    wait = {k: 0 for k in ledger()}
    wait["cash"] = 20
    b = dict(candidate=ledger(), fixed=ledger(known=.02), full_candidate=ledger(20),
             wait=wait, random_median={"cash": 19.5}, cash_delta_vs_random_median=.24,
             account_random_draws=400, per_opportunity_paired_diagnostic={
                 "opportunities": 10, "blocks": 4, "interval": [-.01, .5]})
    stress = copy.deepcopy(b)
    stress["random_median"]["cash"] = 19.9
    stress["cash_delta_vs_random_median"] = -.16
    return dict(selection=dict(signal_clocks=20, matched=10, unmatched=10),
                scenarios=dict(base=b, adverse=stress))


class AcceptanceTest(unittest.TestCase):
    def test_positive_known_can_still_fail(self):
        r = audit(fixture())
        self.assertEqual(r["decision"], "NO_GO")
        self.assertIn("base:POSITIVE_KNOWN_NOT_POSITIVE_ACCOUNT", r["reasons"])
        self.assertIn("CASH_ADVANTAGE_REVERSES_UNDER_STRESS", r["reasons"])
        self.assertIn("FULL_FEE_PROVENANCE_AND_OWN_EXECUTION_NOT_VERIFIED", r["reasons"])

    def test_zero_candidate_buys_and_missing_coverage(self):
        f = fixture()
        f["selection"].update(signal_clocks=21, unmatched=11)
        for mode in f["scenarios"].values():
            mode["full_candidate"]["signals"] += 1
            mode["full_candidate"]["blocked_position"] += 1
            a = mode["candidate"]
            a.update(buys=0, priced=0, unknown=0, cash=20, known=0, stress=0,
                     locked_principal=0, unknown_entry_network=0, no_entry=4)
            mode["cash_delta_vs_random_median"] = 20 - mode["random_median"]["cash"]
        r = audit(f)
        self.assertIn("LOW_MATCH_COVERAGE", r["reasons"])
        self.assertIn("base:NO_EXECUTED_ENTRY", r["reasons"])

    def test_missing_unknown_fee_or_phantom_cash(self):
        f = fixture()
        f["scenarios"]["base"]["candidate"]["unknown_entry_network"] = 0
        with self.assertRaisesRegex(ValueError, "cash does not reconcile"):
            audit(f)

    def test_multiple_unknown(self):
        f = fixture()
        f["scenarios"]["base"]["candidate"].update(unknown=2, priced=1)
        with self.assertRaisesRegex(ValueError, "multiple unresolved"):
            audit(f)

    def test_duplicates_and_non_finite(self):
        with self.assertRaises(ValueError):
            unique([("cash", 2), ("cash", 20)])
        f = fixture()
        f["scenarios"]["base"]["random_median"]["cash"] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            audit(f)


if __name__ == "__main__":
    unittest.main()
