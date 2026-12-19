import unittest
from copy import deepcopy

from research.bank1000 import reprice
from research.sequence_retrain import data, early_data

def row(t, x, p):
    return (t,"fixture",True,1.,x,p)

class RepriceTests(unittest.TestCase):
    def test_constant_mid_has_lost_value_and_size_impact(self):
        e,x=row(2,30.,.00005),row(7,30.,.00005)
        large=reprice.round_trip(e,x,37.5,data.EXEC)
        small=reprice.round_trip(e,x,.75,data.EXEC)
        self.assertLess(large["net_return"],0)
        self.assertGreater(large["entry_curve_impact"],small["entry_curve_impact"])
        self.assertGreater(large["exit_curve_impact"],small["exit_curve_impact"])
        self.assertNotAlmostEqual(large["net_return"],small["net_return"],places=4)
        self.assertNotAlmostEqual(large["net_return"],0.0)

    def test_gross_round_trip_formula_independent(self):
        e,x=row(2,32.,1/3),row(7,45.,1/2)
        f={**data.EXEC,"network_fee_sol":0.,"venue_fee_frac":0.,"slippage_frac":0.}
        # Invariant update on entry 32*96=(32+u)*(96-token).
        cash=37.5;u=cash/f["sol_usd"];token=96.-(32.*96.)/(32.+u)
        # Exit invariant 45*90=(45-gross)*(90+token).
        gross=45.-(45.*90.)/(90.+token)
        got=reprice.round_trip(e,x,cash,f)
        self.assertAlmostEqual(got["net_return"],gross*f["sol_usd"]/cash-1,12)

    def test_base_formula_matches_tape_label(self):
        tape=[row(2,31.,.00005),row(7,36.,.0001)]
        assert data.outcome(tape,0)["status"]=="priced"
        expected=data.outcome(tape,0)["net_return"]
        self.assertAlmostEqual(reprice.round_trip(*tape,.75,data.EXEC)["net_return"],expected,12)

    def test_unknown_and_missed_never_get_a_repriced_exit(self):
        old=data.outcome; early=early_data.outcome
        with reprice.archive_capture(37.5):
            out=data.outcome([row(2,31.,.00005)],0)
            self.assertEqual(out["status"],"unknown_exit")
            self.assertNotIn("_repricing",out)
            out=early_data.outcome([row(42,31.,.00005)],0)
            self.assertEqual(out["status"],"no_entry")
            self.assertNotIn("_repricing",out)
        self.assertIs(old,data.outcome)
        self.assertIs(early,early_data.outcome)

    def test_reject_invalid_state_or_lot(self):
        with self.assertRaises(ValueError):
            reprice.round_trip(row(2,0.,.1),row(7,30.,.1),37.5,data.EXEC)
        with self.assertRaises(ValueError):
            reprice.round_trip(row(2,30.,.1),row(7,30.,.1),.001,data.EXEC)

    def test_parity_checks_input_and_never_uses_changed_labels(self):
        base={"id":"a:4","steps":[[2,3]],"status":"priced","net_return":.125}
        after=deepcopy(base)
        after["_repricing"]={"net_return":.157}
        self.assertTrue(reprice.same_frozen_row(base,after))
        after["steps"][0][1]=5
        self.assertFalse(reprice.same_frozen_row(base,after))

    def test_same_second_order_kept(self):
        tape=[row(2,31.,.00005),row(2,44.,.00009),row(7,35.,.0002),row(7,36.,.0001)]
        expected=reprice.round_trip(tape[0],tape[2],37.5,data.EXEC)
        with reprice.archive_capture(37.5):
            got=data.outcome(tape,0)
        self.assertTrue(got["entry_order_ambiguous"])
        self.assertTrue(got["exit_order_ambiguous"])
        self.assertEqual(got["_repricing"],expected)

if __name__=="__main__":
    unittest.main()
