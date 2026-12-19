from dataclasses import replace
from math import log1p
from types import SimpleNamespace
import unittest

from research.marathon_execution.bank import (
    BASE, Outcome, TRIALS, book, choose, execute, picked, prior, simulate, size_buy, size_sell,
)
from research.sequence_retrain import data, run as harness


def t(sec,x=42.,p=.035): return sec, '', True, 1., x, p


def r(id='a',sec=0):
    return SimpleNamespace(id=id,decision_time=sec,day=sec//86400,steps=((log1p(9.),),))


class Bank(unittest.TestCase):
    def test_equal_source_ticks_default_exact(self):
        tape=[t(-1),t(2),t(4),t(7,p=.037)]
        left=simulate(tape,r(),BASE)
        right=data.outcome(tape,0)
        self.assertEqual((left.buy,left.sell),(right['entry_time'],right['exit_time']))
        self.assertAlmostEqual(left.credit/BASE.lot-1,right['net_return'],11)

    def test_prior_never_reads_same_or_future(self):
        tape=[t(-2),t(0),t(1)]
        self.assertEqual(prior(tape,0)[0],-2)
        self.assertIsNone(choose(tape,0,1,'asof',1))
        self.assertEqual(choose(tape,0,1,'asof',2)[1][0],-2)

    def test_known_bad_boundaries_fail_unknown_and_no_entry(self):
        self.assertEqual(simulate([t(-1),t(4),t(8)],r(),BASE).status,'no_fill')
        self.assertEqual(simulate([t(-1),t(3),t(12)],r(),BASE).status,'unknown')

    def test_quote_equality_not_same_depth(self):
        h,l=t(0,100),t(0,3)
        self.assertGreater(size_buy(h,.75,0.,0.,0.),size_buy(l,.75,0.,0.,0.))

    def test_quote_ties_never_admitted_unique_rule(self):
        tape=[t(2),t(2),t(3)]
        self.assertEqual(choose(tape,2,3,'unique',1)[0],3)
        self.assertIsNone(choose(tape,2,2,'unique',1))

    def test_unknown_freezes_and_recovery_only_marks(self):
        ro=[(r('a',0),Outcome('unknown',10,buy=2)),
            (r('b',14),Outcome('closed',24,buy=16,sell=24,credit=1.))]
        a=book(ro,{'a','b'},replace(BASE,mark_unknown_frac=.5))
        self.assertEqual(a['free_usd'],19.25)
        self.assertEqual(a['marked_proxy_usd'],19.625)
        self.assertEqual(a['counts']['priced'],0)
        self.assertEqual(a['counts']['busy'],1)
        self.assertEqual(a['realized_priced_pnl_usd'],0.)
        b=book(ro,{'a','b'},replace(BASE,sticky_unknown=False))
        self.assertEqual(b['counts']['priced'],1)
        self.assertAlmostEqual(b['free_usd'],19.5)

    def test_no_fill_waits_at_deadline_then_admits(self):
        ro=[(r('a',0),Outcome('no_fill',3,debit_other=.01)),
            (r('b',3),Outcome('closed',10,buy=4,sell=10,credit=1)),
            (r('c',4),Outcome('closed',10,buy=5,sell=10,credit=1))]
        a=book(ro,{'a','b','c'},BASE)
        self.assertEqual(a['counts']['attempts'],2)
        self.assertEqual(a['counts']['busy'],1)
        self.assertAlmostEqual(a['paid_other_usd'],.01)
        self.assertAlmostEqual(a['free_usd'],20.24)

    def test_monotonic_fee_drag_at_same_quotes(self):
        tape=[t(-1),t(2),t(7,p=.037)]
        free=simulate(tape,r(),replace(BASE,entry_net=0,exit_net=0,venue=0,slip=0))
        pay=simulate(tape,r(),BASE)
        self.assertEqual((free.buy,free.sell),(pay.buy,pay.sell))
        self.assertGreater(free.credit,pay.credit)
        self.assertAlmostEqual(free.credit-.75,pay.gross)

    def test_positive_market_mark_can_be_negative_sized(self):
        tape=[t(-1),t(2),t(7,p=.03535)]
        a=simulate(tape,r(),BASE)
        self.assertGreater(a.mark,0.)
        self.assertLess(a.credit-.75,0.)
        self.assertGreater(a.need_move,.01)

    def test_fixed_signal_independent_of_future(self):
        rr=r()
        flag=picked(rr)
        simulate([t(-1),t(2),t(7,p=.080)],rr,BASE)
        simulate([t(-1),t(2),t(7,p=.010)],rr,BASE)
        self.assertIs(picked(rr),flag)

    def test_unique_hypothesis_mechanisms_and_count_parameters_separately(self):
        base=[q.mechanism for q in TRIALS if q.kind=='hypothesis']
        self.assertEqual(len(set(base)),len(base))
        self.assertGreaterEqual(len(base),30)
        for q in TRIALS:
            if q.kind=='parameter_variant': self.assertIn(q.mechanism,base)
