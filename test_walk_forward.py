import unittest

from walk_forward import (LABEL_SPAN, SIZE, first_signal, measure, opportunities,
                          outcome)


def scenario():
    return [(t, f'w{i}', True, .5, 40., 1e-8) for i,t in enumerate(range(20,28))]


class WalkForwardTests(unittest.TestCase):
    def test_feature_window_is_causal(self):
        tape=scenario()
        future=[(29,'new',False,20.,10.,1e-11)]
        self.assertEqual(first_signal(tape,0,100), first_signal(tape+future,0,100))
        self.assertEqual(first_signal(tape,0,100)[0],27)

    def test_exit_deadline_cannot_cross_split(self):
        t=scenario()
        self.assertIsNone(first_signal(t,0,27+LABEL_SPAN))
        self.assertIsNotNone(first_signal(t,0,27+LABEL_SPAN+1))

    def test_no_fill_before_latency(self):
        tape=scenario()+[(28,'w1',True,.5,40.,1e-8)]
        self.assertEqual(outcome(tape,27),('no_entry',0.))
        tape += [(29,'w2',True,.5,40.,1e-8)]
        self.assertEqual(outcome(tape,27),('unknown_exit',-SIZE))
        tape += [(37,'w3',True,.5,40.,1e-8)]
        self.assertEqual(outcome(tape,27)[0],'priced')

    def test_sensitivity_entry_uses_actual_fill_time(self):
        tape=scenario()+[(31,'w1',True,.5,40.,1e-8),(34,'w2',True,.5,40.,1e-8)]
        self.assertEqual(outcome(tape,27),('no_entry',0.))
        self.assertEqual(outcome(tape,27,2),('unknown_exit',-SIZE))
        tape += [(36,'w3',True,.5,40.,1e-8)]
        self.assertEqual(outcome(tape,27,2)[0],'priced')
        self.assertIsNone(first_signal(scenario(),0,27+LABEL_SPAN+2,2))
    def test_exclude_mint_and_no_synthetic_price(self):
        marks=scenario()+[(29,'w2',True,.5,40.,1e-8)]
        self.assertFalse(opportunities({'repeat':marks},0,100,{'repeat'}))
        rows=opportunities({'only':marks},0,100)
        result=measure(rows,[True])
        self.assertEqual(result['priced'],0)
        self.assertEqual(result['unknown'],1)
        self.assertEqual(result['known_pnl_usd'],0.)
        self.assertEqual(result['stress_pnl_usd'],-SIZE)
        self.assertEqual(measure(rows,[False])['stress_pnl_usd'],0.)
