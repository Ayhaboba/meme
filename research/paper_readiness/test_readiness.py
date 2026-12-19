import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from check import CLEAN, Invalid, audit, freeze, load  # noqa: E402

MINT='1'*31+'2'
RUN='a'*32


class PaperReadiness(unittest.TestCase):
    def setUp(self):
        self.spec=freeze(MINT)
        self.spec['created_ns']=99_999_999_998
        self.header=dict(type='session',schema=1,mint=MINT,created_ns=99_999_999_999,
            session_id='a'*32,weights_sha256={'20':self.spec['weights_sha256'].copy()})

    def tick(self,t=100,events=(),pnl=0,cash=20,locked=0,unknown=0,priced=0,signals=0,
             cancelled=0,position=None,reason=None,rows=0):
        e=dict(known_pnl=pnl,free_cash=cash,locked_cost_basis=locked,
            unresolved_cost_basis=locked if unknown else 0.,stress_writeoff=-locked if unknown else 0.,
            stress_pnl=pnl-(locked if unknown else 0),priced_count=priced,unknown_count=unknown,
            cancelled_count=cancelled,unresolved_reason=reason,unknown_by_reason={reason:1} if reason else {})
        s=dict(execution=e,signals=signals,open_order=bool(position or unknown),net=pnl)
        rec=dict(events=[[t,k,MINT,n] for k,n in events],summary=s,position=position)
        return dict(type='tick',t=t,recorded_ns=(t+1)*1_000_000_000+300_000,status='На связи',
            config=CLEAN.copy(),trades=[[]]*rows,profiles={'20':rec})

    def case(self,priced=False):
        pending=dict(mint=MINT,size=.75,buy=None); held=dict(pending,buy=102)
        pending2=dict(pending)
        ticks=[self.tick(100,[('SIGNAL',.75)],signals=1,position=pending),self.tick(101,signals=1,position=pending),
            self.tick(102,[('BUY',.75),('EXIT_REQUEST',1)],cash=19.25,locked=.75,signals=1,position=held)]
        if priced:
            ticks += [self.tick(103,[('SELL',.1),('SIGNAL',.75)],cash=20.1,pnl=.1,priced=1,
                                signals=2,position=pending2),
                      self.tick(104,cash=20.1,pnl=.1,priced=1,signals=2,position=pending2),
                      self.tick(105,[('CANCEL',0)],cash=20.1,pnl=.1,priced=1,signals=2,cancelled=1)]
        else:
            ticks += [self.tick(i,cash=19.25,locked=.75,signals=1,position=held) for i in [103,104,105]]
            ticks += [self.tick(106,[('UNKNOWN',-.75)],cash=19.25,locked=.75,unknown=1,signals=1,reason='quote_deadline')]
        return ticks

    def audit(self,rows,h=None):
        return audit(self.spec,[json.dumps(row) for row in [h or self.header,*rows]])

    def clock(self):
        q=dict(mint=MINT,path='queued',origin='live_ws',quote_id='once',verified_for='once',eligible=True,reason='ready',
               stage='quote_ready',evidence_sha256='1'*64,instruction_quote_id='2'*64)
        for k,n in [('received',1_000_000),('decoded',2_000_000),('proof_ready',4_000_000),('published',5_000_000)]:
            q[k]=[RUN,n]
        return dict(schema=1,clock_id=RUN,decision=[RUN,6_000_000],observed=1,admitted=1,rejected={},quotes=[q],details_omitted=0,
                    followups=[],followups_omitted=0)

    def test_sold_then_new_signal_cancel_same_account(self):
        report=self.audit(self.case(priced=True))
        self.assertEqual((report['ledger']['purchases'],report['ledger']['signals'],report['ledger']['cancels']),(1,2,1))
        self.assertAlmostEqual(report['ledger']['priced_pnl_usd'],.1)
        self.assertAlmostEqual(report['ledger']['free_cash_usd'],20.1)
        self.assertFalse(report['candidate_live_paper_eligible'])

    def test_unpriced_does_not_vanish_or_hit_realized(self):
        rows=self.case()
        r=self.audit(rows)['ledger']
        self.assertEqual((r['free_cash_usd'],r['priced_pnl_usd'],r['locked_cost_basis_usd'],
                          r['zero_recovery_vs_wait_usd'],r['state']),(19.25,0,.75,-.75,'unresolved'))
        rows[-1]['profiles']['20']['summary']['execution']['known_pnl']=-.75
        with self.assertRaisesRegex(Invalid,'cash/P&L/locked'): self.audit(rows)

    def test_refuse_new_signal_while_unknown_or_phantom_price(self):
        rows=self.case()+[self.tick(107,[('SIGNAL',.75)])]
        with self.assertRaisesRegex(Invalid,'locked account'): self.audit(rows)
        rows=self.case(); rows[-1]=self.tick(106,[('SELL',.1),('SELL',.1)])
        with self.assertRaisesRegex(Invalid,'sale without requested'): self.audit(rows)
        rows=self.case()[:2]; rows.append(self.tick(101,[('BUY',.75)]))
        with self.assertRaisesRegex(Invalid,'duplicate or reversed'): self.audit(rows)
        rows=self.case()[:1]+[self.tick(101,[('BUY',.75)])]
        with self.assertRaisesRegex(Invalid,'buy without'): self.audit(rows)

    def test_pending_and_open_tails_are_never_completed(self):
        for n,state,locked in [(1,'pending',0),(3,'await_exit',.75)]:
            r=self.audit(self.case()[:n])['ledger']
            self.assertEqual((r['state'],r['priced_exits'],r['unknown_exits'],r['locked_cost_basis_usd']),(state,0,0,locked))

    def test_known_local_gap_not_network_drop_and_no_unspecified_latency(self):
        ticks=[self.tick(100), self.tick(104)]
        ticks[-1]['status']='Переподключение'
        r=self.audit(ticks)
        self.assertEqual(r['missing_integer_tick_seconds'],3); self.assertEqual(r['observed_reconnect_runs'],1)
        self.assertAlmostEqual(r['bucket_end_to_journal_ms']['p95'],.3)
        self.assertIsNone(r['websocket_delivery_loss']); self.assertIsNone(r['order_fill_latency_ms'])
        self.assertIsNone(r['curve_clock']['receipt_to_proof_ms'])

    def test_even_transient_config_or_weight_change_blocks_session(self):
        bad=[{'capital':10000},{'delay':1},{'hold':15},{'paused':True},{'profile':100},{'paused':0},{'delay':2.0}]
        for patch in bad:
            rows=[self.tick(100),self.tick(101),self.tick(102)]
            rows[1]['config'].update(patch)
            with self.subTest(patch=patch), self.assertRaisesRegex(Invalid,'settings'): self.audit(rows)
        self.header['weights_sha256']['20']['exit']='0'*64
        with self.assertRaisesRegex(Invalid,'weights mismatch'): self.audit([self.tick()])

    def test_wrong_input_never_treated_as_clean(self):
        for patch in [{'type':'shadow'},{'schema':2},{'schema':True},{'mint':'1'*32},
                      {'created_ns':0},{'session_id':'archived'}]:
            with self.subTest(patch=patch), self.assertRaises(Invalid): self.audit([self.tick()],dict(self.header,**patch))
        for seq in [[],[self.tick(),self.tick()], [self.header], [dict(self.tick(),status='unknown')]]:
            with self.assertRaises(Invalid): self.audit(seq)
        for line in ['{"t":1,"t":2}','{"t":NaN}']:
            with self.assertRaises(Invalid): load(line)

    def test_retained_proof_and_handoff_not_transport_latency(self):
        t=self.tick(rows=1); t['curve_clock']=self.clock()
        r=self.audit([t])['curve_clock']
        self.assertEqual(r['receipt_to_proof_ms']['max_ms'],3); self.assertEqual(r['receipt_to_handoff_ms']['max_ms'],4)
        self.assertEqual(r['receipt_to_proof_ms']['n'],1)
        truncated=self.clock(); truncated.update(observed=2,admitted=2,details_omitted=1)
        r=self.audit([dict(self.tick(rows=2),curve_clock=truncated)])['curve_clock']
        self.assertEqual((r['admitted'],r['retained_admitted']),(2,1))

    def test_unknown_build_or_invented_clock_counts_rejected(self):
        self.spec['build_sha256']='0'*64
        with self.assertRaisesRegex(Invalid,'build'): self.audit([self.tick()])
        self.setUp()
        c=self.clock()
        with self.assertRaisesRegex(Invalid,'admissions'): self.audit([dict(self.tick(),curve_clock=c)])
        c['rejected']={'gap':1}
        with self.assertRaisesRegex(Invalid,'quote rejections'):
            self.audit([dict(self.tick(rows=1),curve_clock=c)])

    def test_no_proof_shortcuts(self):
        for field,value in [('verified_for','different'),('published',[RUN,6_000_000]),('decoded',['b'*32,2_000_000]),
                            ('mint','1'*32),('origin','historical')]:
            c=self.clock(); c['quotes'][0][field]=value
            with self.subTest(field=field), self.assertRaisesRegex(Invalid,'unsubstantiated'):
                self.audit([dict(self.tick(rows=1),curve_clock=c)])

    def test_cli_freeze_nonoverwriting_and_refuse_history(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/'spec'; hist=Path(td)/'old.jsonl'
            cmd=[sys.executable,'-B',str(HERE/'check.py')]
            p=subprocess.run(cmd+['freeze','--mint',MINT,'--out',str(out)],capture_output=True,check=True)
            self.assertTrue(out.exists())
            self.assertEqual(subprocess.run(cmd+['freeze','--mint',MINT,'--out',str(out)],capture_output=True).returncode,2)
            hist.write_text(json.dumps(self.header)+'\n'+json.dumps(self.tick())+'\n')
            p=subprocess.run(cmd+['audit','--frozen',str(out),str(hist)],capture_output=True)
            self.assertEqual(p.returncode,2); self.assertFalse(p.stdout)
            self.assertFalse(json.loads(p.stderr)['candidate_live_paper_eligible'])


if __name__=='__main__': unittest.main()
