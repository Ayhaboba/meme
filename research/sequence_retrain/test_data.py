import unittest
from .data import EXEC, SPAN, features, first_signal, outcome


def tick(t, who="w", buy=True, reserve=30., px=1e-8):
    return (t, who, buy, 1., reserve, px)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.past = [tick(t, f"w{t}") for t in range(108,116)]
        self.entry = tick(117)
        self.exit = tick(122)
        self.tape = [*self.past,self.entry,self.exit]
        self.t = 115

    def test_future_changes_no_feature(self):
        original = first_signal(self.tape,100,140)
        altered = first_signal([*self.past, tick(117, px=1.), tick(122, px=2.)],100,140)
        self.assertEqual(original,altered)
        self.assertEqual(original[0],self.t)
        self.assertEqual(len(original[1]),15)
        self.assertEqual(original[1][0], [0.] * 7)
        self.assertEqual(original[1][-1][-1], 1.)

    def test_label_must_fit_complete_cohort_boundary(self):
        self.assertIsNone(first_signal(self.tape,100,self.t+SPAN))
        self.assertIsNotNone(first_signal(self.tape,100,self.t+SPAN+1))

    def test_unknown_not_fabricated_pnl(self):
        label = outcome([*self.past,self.entry], self.t)
        self.assertEqual(label["status"],"unknown_exit")
        self.assertEqual(label["entry_time"],117)
        self.assertFalse(label["exit_available"])
        self.assertIsNone(label["exit_time"])
        self.assertIsNone(label["net_return"])
        self.assertEqual(label["label_ready_time"],125)

    def test_no_entry_different_from_unknown_exit(self):
        label = outcome([*self.past,tick(119)], self.t)
        self.assertIsNone(label["entry_time"])
        self.assertIsNone(label["exit_available"])
        self.assertIsNone(label["net_return"])
        self.assertEqual(label["status"],"no_entry")
        self.assertEqual(label["label_ready_time"],118)

    def test_equal_price_negative_after_costs(self):
        label = outcome(self.tape,self.t)
        self.assertEqual(label["exit_time"],122)
        self.assertTrue(label["exit_available"])
        self.assertLess(label["net_return"],0)
        self.assertEqual(EXEC["size_usd"],.75)

    def test_same_second_ambiguity_retained(self):
        label = outcome([*self.past,self.entry,tick(117,"other"),self.exit,tick(122,"other")],self.t)
        self.assertTrue(label["entry_order_ambiguous"])
        self.assertTrue(label["exit_order_ambiguous"])


if __name__ == "__main__":
    unittest.main()
