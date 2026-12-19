import unittest

from study_chordia import (STAKE, bars, carried_quote, delta_interval, execution, imbalance,
                           ledger, schedule, strict_quote)


def row(t,b=True,v=1.,liq=40.,p=1e-8):
    return t,'wallet',b,v,liq,p


class ChordiaTests(unittest.TestCase):
    def test_exact_published_imbalance(self):
        self.assertEqual(imbalance(3,1,6.,2.),(.5,.5))
        self.assertEqual(imbalance(3,1,1.,3.),(.5,-.5))

    def test_completed_bar_and_censored_boundary(self):
        tape=[row(10),row(11),row(14,False),row(15,False,1000.)]
        shape=list(bars(tape,10,28))
        self.assertEqual([(t,nn,nv) for t,nn,nv,_,_ in shape],[(15,1/3,1/3)])
        self.assertFalse(list(bars(tape,10,27)))

    def test_quote_windows_are_not_future_backfill(self):
        tape=[row(10),row(11),row(13),row(18),row(22)]
        self.assertEqual(strict_quote(tape,12,13)[0],13)
        self.assertEqual(carried_quote(tape,13)[0],11)
        self.assertIsNone(carried_quote(tape,17))
        self.assertEqual(execution(tape,10,'strict')[0],'priced')
        self.assertEqual(execution([row(10),row(13),row(22)],10,'strict'),('unknown_exit',None))
        self.assertEqual(execution([row(10),row(14)],10,'strict'),('no_entry',None))

    def test_calendar_depth_control_and_frozen_cap(self):
        slots,stats=schedule({15:[('x',.5,.9,40.),('y',-.5,-.5,42.),('z',.0,.0,65.)],
                              20:[('x',.5,.9,40.)],30:[('x',.5,.9,40.)]},2,0.)
        self.assertEqual(slots,[(15,'x',['y']),(30,'x',[])])
        self.assertEqual(stats['unmatched_slots'],1)
        p=ledger([(k*15,'unknown_exit',None) for k in range(35)])
        self.assertEqual(p['unknown'],26)
        self.assertEqual(p['cash_blocked'],9)
        self.assertEqual(p['known_pnl_usd'],0)
        self.assertAlmostEqual(p['stress_cash_usd'],20.-26*STAKE)

    def test_paired_contrast_integrates_all_random_alternatives(self):
        # Choosing the first alternative gives +$0.75/slot; choosing the
        # second gives -$0.75/slot. Exact uniform contrast is zero.
        signal=[(10,'no_entry',None),(910,'no_entry',None)]
        alternatives=[[(t,'unknown_exit',None),(t,'priced',STAKE)]
                      for t,_,_ in signal]
        self.assertEqual(delta_interval(signal,alternatives),
                         dict(blocks=2,mean=0.,low=0.,high=0.))
        with self.assertRaisesRegex(ValueError,'clock-matched'):
            delta_interval(signal,[alternatives[1],alternatives[0]])
