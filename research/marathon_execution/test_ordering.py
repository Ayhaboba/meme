from itertools import product
import unittest

from research.marathon_execution.bank import BASE, size_buy, size_sell
from research.marathon_execution.ordering import bracket, stats


def t(sec,x,p): return sec, '', True, 1., x, p


class Ordering(unittest.TestCase):
    def test_exact_cartesian_bounds(self):
        e=[t(2,30.,.03),t(2,40.,.033)]
        x=[t(7,28.,.027),t(7,50.,.032),t(7,39.,.035)]
        lo,f,hi,ne,nx=bracket(e+x,2,7)
        a=[size_sell(o,size_buy(i,BASE.lot,BASE.venue,BASE.entry_net,BASE.slip),
                     BASE.venue,BASE.exit_net,BASE.slip)-BASE.lot for i,o in product(e,x)]
        self.assertAlmostEqual(lo,min(a))
        self.assertAlmostEqual(hi,max(a))
        self.assertAlmostEqual(f,a[0])
        self.assertEqual((ne,nx),(2,3))
        self.assertGreater(lo-hi,-2.)
        self.assertEqual(stats([(lo,f,hi,ne,nx)])['strict_sign_flip_possible'],1)

    def test_unavailable_not_replaced(self):
        with self.assertRaises(ValueError):
            bracket([t(2,30.,.03),t(8,40.,.033)],2,7)
        with self.assertRaises(ValueError):
            bracket([t(2,30.,.03),t(2,40.,.033)],2,2)

    def test_off_second_changed_price_does_not_change_bound(self):
        anchor=[t(2,30.,.03),t(7,40.,.033)]
        self.assertEqual(bracket(anchor,2,7),bracket(anchor+[t(8,80.,.1)],2,7))
