import unittest
from dataclasses import replace
from math import isclose

from research.quote_validity.quote import RULE, Order, Snapshot, quote
from .barrier import continuous_x, projected_exit_barrier
from .pilot import Candidate, ledger, select, features, position, sale, simulate, target, extract

STATE = Snapshot("M",True,RULE,True,False,100,101,180,180,150,30,100,100,True)
ORDER = Order("M","sell",200,1,101,110,8,7)


class BarrierTest(unittest.TestCase):
    def brute(self, state, order, paid, xc, cap, haircut=0):
        k=state.virtual_sol*state.virtual_tokens
        for x in range(state.virtual_sol,xc+1):
            s=replace(state,virtual_sol=x,virtual_tokens=k//x,real_sol=cap)
            q=quote(s,order,105)
            if q.out is not None and (v:=q.out*(10_000-haircut)//10_000-order.network_lamports)>=paid:
                return x,v
        return None,None

    def test_rounding_can_cross_then_fall_and_returns_first_crossing(self):
        k=STATE.virtual_sol*STATE.virtual_tokens
        series=[]
        for x in range(STATE.virtual_sol,240):
            s=replace(STATE,virtual_sol=x,virtual_tokens=k//x)
            series.append(quote(s,ORDER,105).wallet_sol_change)
        self.assertIn((91,90),list(zip(series,series[1:])))
        fit=projected_exit_barrier(STATE,ORDER,105,91,240,150)
        self.assertEqual((fit.x,fit.net),self.brute(STATE,ORDER,91,240,150))
        self.assertEqual(series[fit.x-STATE.virtual_sol+1],90)

    def test_against_brute_force_many_integer_domains(self):
        for fees in ((0,0),(100,100),(95,30),(5021,4978),(1024,2181)):
            for amount in (5,29,100,200):
                s=replace(STATE,protocol_bps=fees[0],creator_bps=fees[1])
                o=replace(ORDER,amount=amount)
                for paid in (1,10,37,91,140,200):
                    for cap in (90,150):
                        result=projected_exit_barrier(s,o,105,paid,249,cap,haircut_bps=25)
                        self.assertEqual((result.x,result.net),self.brute(s,o,paid,249,cap,25))

    def test_archive_cannot_masquerade_as_exact_or_live(self):
        for s in (replace(STATE,native_curve_verified=False),replace(STATE,complete=True),
                  replace(STATE,fee_schedule_verified=False),replace(STATE,usable_ms=106)):
            self.assertIsNone(projected_exit_barrier(s,ORDER,105,91,240,150).x)
        self.assertIsNone(projected_exit_barrier(STATE,ORDER,105,91,240,151).x)

    def test_historical_sell_golden_minimal_target_before_network(self):
        # Same independently checked before-state as quote_validity/test_quote.py.
        s=replace(STATE,virtual_sol=30_000_987_655,virtual_tokens=1_072_964_676_107_294,
                    real_sol=987_655,real_tokens=793_064_676_107_294,
                    protocol_bps=95,creator_bps=30)
        o=replace(ORDER,amount=35_323_892_706,network_lamports=5_000)
        p=projected_exit_barrier(s,o,105,970_306,s.virtual_sol,s.real_sol)
        self.assertEqual((p.x,p.net),(s.virtual_sol,970_306))
        self.assertIsNone(projected_exit_barrier(s,o,105,970_307,s.virtual_sol,s.real_sol).x)

    def test_zero_cost_own_state_is_reversible_and_root_matches(self):
        k=30*1000
        x=30
        delta=.65
        a=k/x-k/(x+delta)
        self.assertTrue(isclose(sale(x+delta,k,a),delta))
        self.assertTrue(isclose(continuous_x(a,k,delta),x+delta))
        self.assertLess(sale(x,k,a),delta)


def tape_row(t,x=35.,yes=True,slot=None):
    return (t,"fixture-buyer",yes,1.,x,x*x/1000,slot or t,0,0)


class ArchiveTests(unittest.TestCase):
    def test_labels_use_future_but_decision_prefix_does_not(self):
        hist=[tape_row(9),tape_row(10)]
        f=features(hist,11,.75,"base",12)
        a=[*hist,tape_row(12),tape_row(18,30)]
        b=[*hist,tape_row(12),tape_row(18,55)]
        sa=simulate(a,[r[0] for r in a],11,.75,"base",True)
        sb=simulate(b,[r[0] for r in b],11,.75,"base",True)
        self.assertEqual(f,features(hist,11,.75,"base",12))
        self.assertNotEqual(sa["pnl"],sb["pnl"])
        self.assertEqual((sa["entry"],sa["exit"]),(12,18))
        self.assertIsNone(simulate(a[:3],[r[0] for r in a[:3]],11,.75,"base",True)["pnl"])

    def test_extra_slot_versus_ambiguous_second(self):
        a=[tape_row(12,slot=1),tape_row(12,slot=2),tape_row(13,slot=3)]
        ts=[r[0] for r in a]
        self.assertEqual(select(a,ts,12,13,True,True),(1,None))
        self.assertEqual(select(a,ts,12,13,False,False),(None,"same_second_order_unproved"))

    def test_unknown_locks_not_a_sale_and_parity_wait(self):
        unknown=Candidate(10,"x","pump",35,10,60,[],
                         {"status":"unknown_exit","pnl":None,"exit":None})
        win=Candidate(30,"y","pump",35,10,60,[],
                     {"status":"priced","pnl":10,"exit":31})
        a=ledger([unknown,win],[True,True],.75)
        self.assertEqual((a["cash"],a["locked"],a["realized"]),(999.25,.75,0))
        self.assertEqual(a["counts"]["occupied"],1)
        self.assertEqual(ledger([unknown,win],[False,False],.75)["cash"],1000)

    def test_large_lot_does_not_bypass_depth_proxy(self):
        o=Candidate(11,"x","pump",35,10,60,[],{"status":"priced","pnl":100,"exit":15})
        a=ledger([o],[True],37.50)
        self.assertEqual(a["counts"]["risk_declined_proxy_virtual_depth"],1)
        self.assertEqual(a["cash"],1000)
