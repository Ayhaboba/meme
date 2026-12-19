"""Adversarial tests for archive semantics; synthetic cases are not evidence of profitability."""
import dataclasses
import tempfile
import unittest
from pathlib import Path

from breadth_archive import CPI, PUMP, TOPIC, Event, checked, ordered_visible, side, witness
from breadth_replay import Bar, Outcome, account, buy, execute, observations, paired, select, sell, FX, INITIAL, STAKE, SCENARIOS


def e(b=0, **kw):
    d=dict(b=b,a=b+2,slot=b+400,ix=0,sig=f's{b}',ident=b'foo',mint='one',who='wallet',buy=True,
           ds=100000000,dt=100000000,vs=40000000000,vt=1000000000000000,rs=10000000000,
           rt=500000000000000,fee=950000,cfee=300000,fb=95,cb=30)
    d.update(kw);return Event(**d)


def ops(*args):
    return '['+', '.join(PUMP+':'+x for x in args)+']'


class QuoteAndClock(unittest.TestCase):
    def test_instruction_text_or_sol_column_are_not_currency_evidence(self):
        self.assertTrue(witness(ops('66063d1201daebea',CPI),True))
        self.assertFalse(witness(ops('5df6823ce7e940b2',CPI),False))  # TradeEvent label still "sell".
        self.assertFalse(witness(ops('33e685a4017f83ad',CPI),True))
        self.assertFalse(witness(ops('66063d1201daebea',CPI,'33e685a4017f83ad'),True))
        self.assertFalse(witness(ops('66063d1201daebea',CPI,CPI),True))
        self.assertFalse(witness(ops('66063d1201daebea',CPI,'oops'),True))
        self.assertFalse(witness(ops('66063d1201daebea',CPI).replace(PUMP,'foreign'),True))
        self.assertFalse(e(topic='pumpswap.trade').valid())
        self.assertFalse(e(ds=0).valid())
        self.assertIsNone(side('sell',True));self.assertFalse(side('sell',None))

    def test_unknown_order_and_data_not_silently_sorted(self):
        self.assertIsNone(ordered_visible([e(ix=None),e(ix=1)],6))
        self.assertIsNone(ordered_visible([e(),e(sig='other')],6))
        self.assertIsNone(ordered_visible([e(vs=None)],5))
        self.assertIsNone(ordered_visible([e(who='')],5))
        self.assertEqual([x.ix for x in ordered_visible([e(ix=5),e(ix=2)],6)],[2,5])

    def test_late_rows_do_not_revise_decision_or_quote(self):
        self.assertEqual(ordered_visible([e(a=4)],2),[])
        self.assertEqual(ordered_visible([e(ix=3),e(ix=1,a=3)],2),[e(ix=3)])
        d={b:[e(b,who=f'u{b}')] for b in (50,53,75,76,77,79)}
        def get(table,proof):
            return observations({'one':table},proof,0,200)
        # Add a late bad record that did not arrive by decision E+1=81.
        a,quotes,_=get(d,{'one':(1,0)})
        b,qs,_=get({**d,77:[*d[77],e(77,ix=2,who='',a=91)]},{'one':(1,0)})
        self.assertEqual(a[81],b[81]);self.assertEqual(qs['one'][0],quotes['one'][0])
        self.assertNotIn(81,get(d,{'one':(82,80)})[0])
        self.assertEqual(get(d,{})[0],{})
        self.assertEqual(get(d,{})[1],{})

    def test_no_new_person_proof_repeated_buyer_does_not_count_twice(self):
        es={b:[e(b,who=s)] for b,s in ((40,'seen'),(70,'seen'),(71,'new'),(72,'new'),(73,'new2'))}
        d,_,_=observations({'one':es},{'one':(1,0)},0,200)
        self.assertEqual(d[81][0].u,2);self.assertFalse(d[81][0].signal())

    def test_control_has_no_access_to_outcomes(self):
        a,b,c=Bar('top',5,4,4,38),Bar('peer',5,4,1,39),Bar('wrong depth',5,4,0,88)
        slots,_,s=select({90:[a,b,c],110:[a]})
        self.assertEqual(slots,[(90,'top',['peer'],'top')]);self.assertEqual(s['unmatched'],1)

    def test_fees_zero_or_cashback_missing_are_not_free(self):
        native=e(); rebate=e(cb=0,cfee=0); exempt=e(cb=0,fb=0,cfee=0,fee=0)
        q,d=buy(native,25)
        self.assertEqual(q,buy(rebate,25)[0]);self.assertEqual(q,buy(exempt,25)[0])
        self.assertGreater(buy(rebate,25)[1][2],0);self.assertEqual(d[2],0)
        self.assertEqual(sell(native,q,25)[0],sell(exempt,q,25)[0])
        self.assertLess(sell(native,q,25)[0]*FX,STAKE);self.assertIsNone(buy(e(rt=1),0))
        self.assertIsNone(sell(e(rs=1),q,0))

    def test_expiry_never_uses_last_old_price(self):
        books={'m':([2,4,11],[e(0),e(2),e(9)])}
        t=3; ok=execute(books,'m',t,SCENARIOS['base']);self.assertEqual((ok.entry,ok.sold),(4,11))
        empty=execute(books,'m',15,SCENARIOS['base']);self.assertEqual(empty.status,'no_entry')
        del books['m'][0][-1];del books['m'][1][-1]
        x=execute(books,'m',t,SCENARIOS['base']);self.assertEqual(x.status,'unknown')
        self.assertIsNone(x.sold);self.assertEqual(x.pnl,0);self.assertLess(x.stress,-.75)

    def test_open_position_keeps_full_slot_and_separates_cost(self):
        unk=Outcome('unknown',2,'a',12,4,None,.76,0,.01)
        later=Outcome('priced',100,'b',110,103,110,.76,10,.01)
        a=account([unk,later]);self.assertEqual(a['buys'],1);self.assertEqual(a['priced'],0)
        self.assertEqual(a['blocked_position'],1);self.assertEqual(a['known'],0)
        self.assertEqual(a['locked_principal'],.75);self.assertEqual(a['cash'],19.24)
        self.assertEqual(a['unknown_entry_network'],.01)
        self.assertEqual(account([])['cash'],20)
        self.assertEqual(account([Outcome('no_entry',5,'m',7)],reserve_cost=21)['blocked_budget'],1)

    def test_paired_statistics_not_portfolio_or_missing_zero(self):
        slots=[(1,'m',['a'],'m'),(401,'m',['a'],'m')]
        d={(1,'m'):Outcome('unknown',1,'m',10,3,None,.76),
           (1,'a'):Outcome('no_entry',1,'a',5),
           (401,'m'):Outcome('priced',401,'m',410,403,410,.76,.80),
           (401,'a'):Outcome('no_entry',401,'a',405)}
        result=paired(slots,d);self.assertAlmostEqual(result['avg'],-.36)
        self.assertEqual(result['blocks'],2);self.assertLess(result['interval'][0],0)

    def test_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'data';p.write_bytes(b'bad')
            with self.assertRaises(ValueError): checked(p,'not that source')

class FeedIsolation(unittest.TestCase):
    def test_older_slot_never_overwrites_newer_quote(self):
        es={1:[e(1,slot=990)],2:[e(2,slot=801)],3:[e(3,slot=1000)]}
        _,books,qa=observations({'one':es},{'one':(0,0)},0,100)
        self.assertEqual(books['one'][0],[3,5]);self.assertEqual(qa['stale_or_reversed_quotes_rejected'],1)
    def test_quarantine_starts_only_after_conflict_observed(self):
        es={1:[e(1)],2:[e(2,topic='pumpswap.trade',a=6)],3:[e(3)],4:[e(4)],5:[e(5)]}
        _,books,_=observations({'one':es},{'one':(0,0)},0,100)
        self.assertEqual(books['one'][0],[3,5])
