import csv
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from research.july_replay import source
from research.july_replay.engine import BASE, ADVERSE, one_scenario, price, run
from research.policy_contract.audit import freeze
from study_chordia import CUTOFF, STAKE, execution


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.plan, self.tapes, self.meta = source.demo()

    def evaluate(self, **kw):
        return run(self.plan,self.tapes,self.meta,True,export=True,draws=5,**kw)

    def test_base_preserves_frozen_execution_and_pricing(self):
        for slot in self.plan:
            for m in (slot.candidate, *slot.alternatives):
                d = price(self.tapes[m],slot.clock,BASE)
                self.assertEqual((d.status,d.net),execution(self.tapes[m],slot.clock,'strict'))

    def test_one_unknown_locks_and_never_credits_copy_of_future_trade(self):
        out, events = self.evaluate()
        base = out['scenarios']['base']
        a=base['candidate']
        self.assertEqual((a['attempts'],a['buys'],a['priced'],a['unknown'],a['unresolved_blocked']),(2,2,1,1,1))
        self.assertAlmostEqual(a['free_cash_usd'],20+a['known_pnl_usd']-STAKE)
        self.assertIsNone(a['final_equity_usd'])
        self.assertEqual((base['wait']['free_cash_usd'],base['wait']['buys']),(20,0))
        episode = [e for e in events if e['opportunity_id']=='candidate/SYN_A/130']
        self.assertEqual([e['reason'] for e in episode if e['kind']=='decision'],['blocked_unresolved'])
        self.assertFalse(any(e['kind'] in ('buy','sell') for e in episode))
        self.assertEqual((out['scheduled'],out['unmatched'],out['matched']),(4,1,3))

    def test_event_contract_clock_units_and_nonfilled_rows(self):
        _,es=self.evaluate()
        keys=('schema','event_id','opportunity_id','mint','policy','kind','source_clock','time_s','tier','reason','value','unit')
        self.assertEqual(len(es),len({e['event_id'] for e in es}))
        self.assertTrue(all(k in e for e in es for k in keys))
        self.assertEqual({e['source_clock'] for e in es},{'synthetic_s'})
        self.assertEqual({e['tier'] for e in es},{'synthetic'})
        self.assertEqual({e['time_s'] for e in es if e['kind']=='unknown'},{125})
        for e in es:
            if e['kind'] in ('decision','timeout','unknown'):
                self.assertIsNone(e['value']); self.assertIsNone(e['unit'])
                self.assertNotIn('effective_value',e)
        buy,sell = [e for e in es if e['opportunity_id']=='candidate/SYN_A/100' and e['kind'] in ('buy','sell')]
        self.assertGreater(buy['effective_value'],buy['value'])
        self.assertLess(sell['effective_value'],sell['value'])
        self.assertTrue(all(e['kind'] not in ('buy','sell') for e in es if e['policy']=='wait'))

    def test_changed_future_exit_does_not_change_earlier_decision_or_buy(self):
        def prefix():
            _,es = self.evaluate(chart_mint='SYN_A',chart_policy='candidate')
            return [e for e in es if e['time_s']<107]
        before=prefix()
        self.tapes['SYN_A']=[r[:-1]+(r[-1]*0.1,) if r[0]>=107 else r for r in self.tapes['SYN_A']]
        self.assertEqual(prefix(),before)

    def test_equal_second_is_ambiguous_not_a_measured_fill(self):
        def r(t,p): return (t,'a',True,.5,40.,p)
        x,y,z=r(2,1e-8),r(2,4e-8),r(7,2e-8)
        self.assertGreater(price([x,y,z],0,BASE).net,0)
        self.assertLess(price([y,x,z],0,BASE).net,0)

    def test_adverse_disallows_overlapping_extended_quote_windows(self):
        plan = freeze([(0,'SYN_A',['SYN_B']),(12,'SYN_A',['SYN_B'])])
        with self.assertRaisesRegex(ValueError,'overlap'):
            one_scenario(plan,self.tapes,ADVERSE,draws=1)

    def test_filter_changes_only_rendered_events_not_accounts(self):
        a, raw = self.evaluate()
        b, subset = self.evaluate(chart_mint='SYN_B',chart_policy='random')
        self.assertEqual(a,b)
        self.assertEqual(subset,[e for e in raw if e['mint']=='SYN_B' and e['policy']=='random'])
        with self.assertRaisesRegex(ValueError,'absent'):
            self.evaluate(chart_mint='missing')

    def test_unknown_versus_timeout_have_distinct_entry_and_event_types(self):
        _,es=self.evaluate()
        self.assertEqual([e['kind'] for e in es if e['opportunity_id']=='random/SYN_B/100' and e['kind']!='quote'],
                         ['decision','timeout'])
        self.assertEqual([e['kind'] for e in es if e['opportunity_id']=='candidate/SYN_A/115' and e['kind']!='quote'],
                         ['decision','buy','unknown'])

    def test_causal_profit_is_not_invented_when_archive_is_timestamp_only(self):
        r,_=run(self.plan,self.tapes,self.meta,False,draws=1)
        self.assertEqual(r['causal']['status'],'unidentifiable')
        self.assertIsNone(r['causal']['causal_opportunities'])
        self.assertIsNone(r['causal']['pnl_estimate_usd'])
        self.assertFalse(r['promote'])

    def test_reader_refuses_nonpinned_file_reads_only_correct_member_in_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'toy.zip'
            f=io.StringIO(); w=csv.writer(f); w.writerow(source.HEADER)
            for m in ('x','y'):
                for offset in (-10,-9,-6,0,1,2,60):
                    w.writerow((m,CUTOFF+offset,'w','buy',1.,39.,.1))
            with ZipFile(p,'w') as z:
                z.writestr('abc/data/july.csv.gz',gzip.compress(f.getvalue().encode()))
                z.writestr('abc/data/earlier.csv.gz',b'not even gzip')
            with self.assertRaisesRegex(ValueError,'not the pinned'):
                source.load_july(p)
            with patch.object(source,'verify_source') as pin:
                plan,tapes,meta=source.load_july(p)
                pin.assert_called_once_with(p)
            self.assertEqual(meta['rows'],14)
            self.assertEqual(len(plan),1)
            self.assertEqual(set(tapes),{'x','y'})

    def test_cli_writes_new_file_only_and_emits_report(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'events.jsonl'
            cmd=[sys.executable,'-B','-m','research.july_replay','--demo','--events',str(target)]
            out=subprocess.run(cmd,capture_output=True,text=True,check=True)
            data=json.loads(out.stdout)
            self.assertEqual(len(target.read_text().splitlines()),data['exported_event_count'])
            first=target.read_bytes()
            second=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(second.returncode,0)
            self.assertEqual(first,target.read_bytes())


if __name__ == '__main__':
    unittest.main()
