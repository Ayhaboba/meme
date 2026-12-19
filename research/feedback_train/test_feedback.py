"""Deterministic fictional paper events; these tests are not a performance result."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from feedback import NS, Invalid, Example, collect, encoded, fit_rows, main, split
from shadow import SCHEMA, Shadow


MINT = 'SYNTHETIC'
DAY = 86400
BASE = 1767225600  # 2026-01-01 UTC; fictional fixtures unrelated to all project datasets.
SCOPE = '0'*64


def journal(path, day=0, duplicate=False, *, capital=20., bad_tick=None, hold=20, delay=1):
    start = BASE + day * DAY
    head = dict(type='session', schema=1, session_id='session'+str(day), mint=MINT, created_ns=start*NS,
                weights_sha256={'20':dict(multi='a'*64,entry='b'*64,exit='c'*64)}, feature_names=['flow','reserve'])
    content = [head]
    config = dict(hold=hold, delay=delay, threshold=10, profile=20, paused=False)

    def at(t, kind=None, value=0, *, state='На связи', selected=None, xs=None, p=None, settings=None, omit_prev=False):
        if len(content)>1 and not omit_prev:
            for missing in range(content[-1]['t']-start+1,t):
                at(missing)
        conf = (config if settings is None else settings).copy()
        summary = None
        if capital is not None:
            active = 100 if t % 2 else 20
            conf.update(profile=active, capital=(capital if active==20 else 99.))
            summary = dict(execution=dict(free_cash=capital-1.4,locked_cost_basis=1.15),net=-.25)
            if t == bad_tick:
                conf['capital'] = 9999.
        content.append(dict(type='tick', t=start+t, recorded_ns=(start+t+1)*NS+1, status=state, config=conf,
                            profiles={'20':dict(action=kind or 'WAIT',events=[[start+t, kind, MINT, value]] if kind else [],
                                                selected=selected,features=xs,position=p,summary=summary)}))

    def case(t, x, result, failure=None):
        at(t, 'SIGNAL', .75, selected=dict(mint=MINT, t=start+t, horizon=5, size=.75), xs=x)
        buy = t + delay
        requested, deadline = buy+1, min(buy+5,buy+hold)
        at(buy,'BUY',.75)
        pos = dict(mint=MINT,exit_due=start+requested+1,deadline=start+deadline)
        at(requested,'EXIT_REQUEST',3,p=pos if failure!='no_window' else None)
        if failure!='skipped_tick':
            at(requested+1, state='Переподключение' if failure=='disconnect' else 'На связи',
               settings=dict(config,threshold=1) if failure=='policy_change' else config)
        at(deadline if result is None else requested+2, 'UNKNOWN' if result is None else 'SELL',
           -.75 if result is None else result, omit_prev=failure=='skipped_tick')

    for i,(t,x,result,err) in enumerate([(5,[1,5],.04,None),(14,[0,3],-.07,None),
                                       (24,[1,2],None,None),(34,[0,4],None,'disconnect'),
                                       (44,[1,4],None,'no_window'),(54,[1,7],-.08,'skipped_tick'),
                                       (64,[1,7],None,'policy_change')],1):
        case(t+i*(delay-1),x,result,err)
    t = 71 + 8*(delay-1)
    at(t, selected=dict(mint=MINT, t=start+t, horizon=5, size=.75), xs=[10,10])
    t += 4
    at(t,'SIGNAL',.75, selected=dict(mint=MINT, t=start+t, horizon=5, size=.75),xs=[1,4])
    at(t+delay,'CANCEL')
    t += 7 + delay
    at(t,'SIGNAL',.75, selected=dict(mint=MINT, t=start+t, horizon=5, size=.75),xs=[1,4])
    if duplicate:
        content.append(content[-1])
    path.write_text(''.join(encoded(row)+'\n' for row in content),encoding='utf-8')
    return path


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.journals = [journal(self.root/f'{i}.jsonl',i) for i in range(3)]

    def test_selected_separate_from_observable_maturity(self):
        rows,counts,names = collect(self.journals,'20',75)
        self.assertEqual(len(rows),9)
        self.assertEqual(sum(r.pnl is None for r in rows),3)
        self.assertEqual([r.pnl for r in rows[:3]],[.04,-.07,None])
        self.assertEqual(counts['unknown_exit_not_labelled'],9)
        self.assertEqual(counts['priced_but_not_eligible'],3)
        self.assertEqual(counts['wait_ticks_unlabelled'],3)
        self.assertEqual(counts['right_censored_unlabelled'],3)
        self.assertEqual(counts['cancelled_unlabelled'],3)
        self.assertEqual(names,['flow','reserve','@selected_horizon','@selected_size_usd'])
        self.assertEqual(len({r.decision_id for r in rows}),9)

    def test_two_independent_cpu_heads_and_exclusive_output(self):
        out = self.root/'candidate.json'
        args=['fit',*map(str,self.journals),'--profile','20','--validation-start','2026-01-02T00:00:00+00:00',
              '--test-start','2026-01-03T00:00:00+00:00','--min-rows','2','--out',str(out)]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(main(args),0)
            first = out.read_bytes()
            self.assertEqual(main(args),2)
        self.assertEqual(first,out.read_bytes())
        artifact = json.loads(first)
        self.assertEqual(artifact['status'],'research_only_do_not_autoload')
        self.assertEqual(artifact['heads']['net_pnl_usd']['rows_train_validation_test'],[2,2,2])
        self.assertEqual(artifact['heads']['exit_quote_available']['rows_train_validation_test'],[3,3,3])
        self.assertEqual(artifact['heads']['exit_quote_available']['metrics']['test']['available'],2)
        rows,counts,names = collect(self.journals,'20',75)
        with self.assertRaisesRegex(Invalid,'no trainable heads'):
            fit_rows(rows,names,counts,(BASE+DAY)*NS,(BASE+2*DAY)*NS,75,10,'cpu')
        self.assertFalse(any(self.root.glob('*.npz')))

    def test_full_horizon_purge_and_duplicate_input(self):
        row = Example((BASE+90)*NS,(BASE+91)*NS,(1.,),.1,True,SCOPE,SCOPE)
        groups,dropped = split([row],(BASE+100)*NS,(BASE+200)*NS,30)
        self.assertEqual([len(g) for g in groups],[0,0,0])
        self.assertEqual(dropped,1)
        with self.assertRaisesRegex(Invalid,'repeated'):
            collect([self.journals[0],self.journals[0]],'20',75)
        with self.assertRaisesRegex(Invalid,'regressing'):
            collect([journal(self.root/'repeat.jsonl',duplicate=True)],'20',75)

    def test_profile_capital_scope_is_not_displayed_capital(self):
        old, _, _ = collect(self.journals[:1],'20',75)
        custom = journal(self.root/'custom.jsonl',3,capital=10_000.)
        new, _, _ = collect([custom],'20',75)
        self.assertEqual(len(new),3)
        self.assertEqual(len({r.scope for r in new}),1)  # display flips every tick
        self.assertNotEqual(new[0].scope,old[0].scope)
        corrupted = journal(self.root/'capital-mismatch.jsonl',4,capital=10_000.,bad_tick=6)
        broken, counts, _ = collect([corrupted],'20',75)
        self.assertEqual(len(broken),2)
        self.assertEqual(counts['ticks_without_verified_profile_capital'],1)
        self.assertEqual(counts['priced_but_not_eligible'],2)

    def test_legacy_or_incomplete_capital_is_not_inferred(self):
        missing = journal(self.root/'legacy.jsonl',3,capital=None)
        rows,counts,_ = collect([missing],'20',75)
        self.assertFalse(rows)
        self.assertEqual(counts['ticks_without_verified_profile_capital'],counts['ticks'])

    def test_buy_before_recorded_delay_cannot_label_outcomes(self):
        path = self.journals[0]
        events = [json.loads(line) for line in path.read_text().splitlines()]
        for row in events[1:]:
            row['config']['delay'] = 2
        path.write_text(''.join(encoded(row)+'\n' for row in events),encoding='utf-8')
        rows,counts,_ = collect([path],'20',75)
        self.assertFalse(rows)
        self.assertEqual(counts['buys_outside_signal_delay'],7)

    def test_ui_longest_finite_hold_and_delay_have_a_full_purge_window(self):
        long = [journal(self.root/f'long{i}.jsonl',i,hold=600,delay=60) for i in range(3)]
        rows,counts,_ = collect(long,'20',660)
        self.assertFalse(rows)
        self.assertEqual(counts['signals_unbounded_under_declared_horizon'],27)
        out = self.root/'long-candidate.json'
        args=['fit',*map(str,long),'--profile','20','--validation-start','2026-01-02T00:00:00+00:00',
              '--test-start','2026-01-03T00:00:00+00:00','--min-rows','2','--max-label-seconds','670','--out',str(out)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(args),0)
        self.assertEqual(json.loads(out.read_bytes())['horizon_seconds'],670)

    def test_unavailable_cuda_rejected_before_reading_input(self):
        with patch('feedback.cuda_module',side_effect=Invalid('test CUDA unavailable')), redirect_stderr(io.StringIO()) as stderr:
            rc = main(['fit',str(self.root/'missing.jsonl'),'--profile','20','--validation-start','2026-01-02T00:00:00+00:00',
                       '--test-start','2026-01-03T00:00:00+00:00','--device','cuda','--out',str(self.root/'possible.json')])
        self.assertEqual(rc,2)
        self.assertIn('test CUDA unavailable',stderr.getvalue())


class ShadowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/'shadow.sqlite'
        self.s = Shadow(self.path,'test')
        self.addCleanup(lambda:self.s.close())

    def send(self,t,kind,**values):
        event=dict(schema=SCHEMA,clock_id='test',kind=kind,id=values.pop('id',kind+str(t)),mono_ns=int(t*NS),**values)
        self.s.push(event)
        return event

    def wait(self,t):
        return self.send(t,'decision',mint=MINT,action='WAIT',model_sha256='a'*64,feature_sha256='f'*64,features=[.1,.2])

    def quote(self,t,key='1',old=None,x=30.):
        return self.send(t,'quote',mint=MINT,venue='pump_curve',asset='SOL',proof_sha256='3'*64,
                         quote_identity_sha256=key*64,reserve_sol=x,reserve_token=1_000_000_000.,
                         quote_received_ns=int((t if old is None else old)*NS),proof_ready_ns=int(t*NS))

    def state(self):
        return dict(self.s.db.execute('SELECT * FROM trials ORDER BY action_ns DESC LIMIT 1').fetchone())

    def test_two_trial_signs_future_quote_restart_idempotency(self):
        msg = self.wait(10)
        self.quote(10.5,'1')
        self.assertEqual(self.state()['state'],'pending')
        self.quote(11.25,'2')
        self.assertEqual(self.state()['state'],'open')
        self.s.close()
        self.s = Shadow(self.path,'test')
        self.assertFalse(self.s.push(msg))
        with self.assertRaisesRegex(Invalid,'changed body'):
            self.s.push(dict(msg,features=[99.]))
        self.quote(25.,'4',x=50.) # not due yet
        self.assertEqual(self.state()['state'],'open')
        with self.assertRaisesRegex(Invalid,'changed reserves'):
            self.quote(28.,'2',x=50.)
        self.quote(28.,'2') # repeat of the entry quote is not a new exit
        self.assertEqual(self.state()['state'],'open')
        self.quote(28.1,'5',x=50.)
        self.assertEqual(self.state()['state'],'priced')
        self.assertGreater(self.state()['net_usd'],0)
        self.assertEqual(self.state()['entry_ns'],int(11.25*NS))
        self.wait(40)
        self.quote(41.25,'6')
        self.quote(57.5,'7')
        self.assertLess(self.state()['net_usd'],0)
        self.assertEqual(self.s.status(),{'priced':2})

    def test_distinct_late_coverage_and_no_quote_outcomes(self):
        self.wait(10)
        self.quote(11.1,'1')
        self.quote(30.,'2') # after exit deadline
        self.assertEqual(self.state()['state'],'exit_unpriced')
        self.assertIsNone(self.state()['net_usd'])
        self.wait(31)
        self.quote(32.4,'3',old=31.9)
        self.send(33.1,'watermark')
        self.assertEqual(self.state()['state'],'entry_unfilled')
        self.wait(40)
        self.quote(41,'4')
        self.send(60,'gap_start') # confidence in transport before discovery is not assumed
        self.assertEqual(self.state()['state'],'gap_after_entry')
        with self.assertRaisesRegex(Invalid,'known gap'):
            self.quote(61,'5')
        self.send(62,'gap_end')
        self.wait(63)
        self.send(63.1,'gap_start')
        self.assertEqual(self.state()['state'],'gap_before_entry')

    def test_provenance_fields_recent_real_ingress_and_no_retrospective_tags(self):
        self.wait(100)
        event=dict(schema=SCHEMA,clock_id='test',kind='quote',id='live',mono_ns=101*NS,mint=MINT,
                   venue='pump_curve',asset='SOL',proof_sha256='3'*64,quote_identity_sha256='4'*64,
                   reserve_sol=30.,reserve_token=1_000_000_000.,quote_received_ns=101*NS,proof_ready_ns=101*NS)
        with self.assertRaisesRegex(Invalid,'stale'):
            self.s.push(event,104*NS)
        with self.assertRaisesRegex(Invalid,'unsupported'):
            self.s.push(dict(event,asset='USDC'),101*NS)
        self.s.push(event,int(101.6*NS))
        self.assertEqual(self.state()['entry_ns'],int(101.6*NS))
        with self.assertRaisesRegex(Invalid,'explicit prospective WAIT'):
            self.send(103,'decision',mint=MINT,action='BUY',model_sha256='a'*64,feature_sha256='f'*64,features=[.1])
        with self.assertRaisesRegex(Invalid,'different stream'):
            Shadow(self.path,'other')


if __name__ == '__main__':
    unittest.main()
