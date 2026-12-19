import unittest, json, gzip
from unittest.mock import patch
from agent import Agent,Networks,execution_accounting
from calibration import Shadow
from feed import Monitor
from oracle import np,ROOT,H,Q,features
from decisions import select
from model import K

def bucket(t):
    return {'m':[(t,'user',True,1.,40.,1e8)]}
class Mock:
    exit=None
    def forecast(self,x):
        p=np.zeros((len(x),3*K+20),'f')
        p[:,27]=.05
        p[:,0]=.01
        p[:,3*K+1]=.9
        return p,np.ones((len(x),4),'f')*.3

class AgentTests(unittest.TestCase):
    def test_weights_grid(self):
        p,b=Networks().forecast(np.array([features(bucket(1)['m'],1)],'f'))
        self.assertEqual(p.shape,(1,155))
        self.assertEqual(b.shape,(1,4))
        self.assertTrue(np.isfinite(p).all())
    def test_reject(self):
        a=Agent(Mock(),threshold=.9)
        a.live(0,bucket(0))
        self.assertFalse(a.book)
    def test_no_fill(self):
        a=Agent(Mock())
        a.live(0,bucket(0))
        a.live(1,bucket(1))
        self.assertNotIn('qty',a.p)
        a.live(2,{})
        self.assertEqual(a.book[0]['kind'],'CANCEL')
        self.assertEqual(a.cash,20.)
        self.assertEqual(a.summary()['execution']['cancelled_count'],1)
        self.assertEqual(a.summary()['execution']['unknown_count'],0)
    def test_change_plan(self):
        for h in (1,5,11,18,40):
            a=Agent(Mock())
            with patch('agent.review',side_effect=lambda n,f,p,t,l:dict(age=t-2,action='SELL' if t==h+1 else 'HOLD')):
                for t in range(h+3):a.live(t,bucket(t))
            o=a.book[0]
            self.assertEqual(o['initial'],10)
            self.assertEqual(o['end']-o['buy'],h)
            self.assertEqual(o['kind'],'SELL')
    def test_limit_missing(self):
        n=Mock()
        n.exit=Networks().exit
        a=Agent(n,limit=1)
        for t in range(3):a.live(t,bucket(t))
        a.live(3,{})
        self.assertEqual(a.cash,19.5)
        self.assertEqual(a.book[0]['kind'],'UNKNOWN')
        self.assertIsNone(a.book[0]['proceeds'])
        s=a.summary()
        self.assertEqual(s['execution']['unknown_by_reason'],{'quote_deadline':1})
        self.assertEqual(s['execution']['known_pnl'],0.)
        self.assertEqual(s['execution']['stress_pnl'],s['net'])
    def test_limit_no_exit_request(self):
        a=Agent(Mock(),limit=1)
        with patch('agent.review',return_value=dict(action='HOLD',age=0)):
            for t in range(3):a.live(t,bucket(t))
            a.live(3,{})
        self.assertEqual(a.summary()['execution']['unknown_by_reason'],{'holding_limit':1})
        self.assertEqual(a.cash,19.5)
    def test_stale(self):
        a=Agent(Mock())
        with patch('agent.review',return_value=dict(action='SELL',age=0)):
            for t in range(3):a.live(t,bucket(t))
            for t in range(3,7):a.live(t,{})
        self.assertEqual(a.book[0]['kind'],'UNKNOWN')
        self.assertEqual(a.summary()['execution']['unknown_by_reason'],{'quote_deadline':1})
        self.assertIsNone(a.book[0]['proceeds'])
        self.assertEqual(a.losses,1)
    def test_execution_accounting_mixed_outcomes(self):
        a=Agent(Mock())
        for size,value,status,reason in (
            (.5,.75,'SELL',None),(.5,.4,'SELL',None),(.75,0.,'UNKNOWN','end_of_data'),
        ):
            rec=dict(mint='m',size=size,kind='OPEN',reviews=[],buy=1)
            a.book.append(rec)
            a.p=dict(mint='m',size=size,rec=rec)
            a.close(2,value,status,reason)
        a.book.extend([dict(kind='CANCEL'),dict(kind='OPEN')])
        s=a.summary()
        x=s['execution']
        self.assertEqual((x['priced_count'],x['unknown_count'],x['cancelled_count']),(2,1,1))
        self.assertEqual(x['unknown_by_reason'],{'end_of_data':1})
        self.assertAlmostEqual(x['known_pnl'],.15)
        self.assertAlmostEqual(x['stress_writeoff'],-.75)
        self.assertAlmostEqual(x['stress_pnl'],s['net'])
        self.assertEqual(a.book[0]['proceeds'],.75)
        self.assertIsNone(a.book[2]['proceeds'])
        self.assertEqual(s['filled'],3)  # Legacy field for old reports.
    def test_risk(self):
        a=Agent(Mock())
        a.losses=3
        a.live(0,bucket(0))
        self.assertEqual(a.note,'STOP')
    def test_delay_learning(self):
        s=Shadow()
        s.forecast(1,'m',.8)
        s.observe(2,{'m'})
        self.assertEqual(s.n,0)
        s.observe(3,set())
        self.assertAlmostEqual(s.original,.64)
    def test_monitor(self):
        import feed
        m=Monitor()
        m.advance(1,bucket(1))
        d=json.loads(feed.snapshot)
        self.assertEqual(d['trades'],1)
        self.assertEqual(len(d['prediction']['grid']),45)
        self.assertEqual(d['summary']['execution']['priced_count'],0)
        self.assertTrue(all(a.strict for a in m.agents.values()))
    def test_report(self):
        data=json.loads((ROOT/'reports/results.json').read_text())
        with gzip.open(ROOT/'reports/examples.json.gz','rt') as f:orders=json.load(f)
        self.assertEqual(len(orders),sum(data[k]['rolling']['signals'] for k in ('explore','holdout')))
        x=execution_accounting(orders)
        priced=[o for o in orders if o['kind']=='SELL']
        removed=[o for o in orders if o['kind']=='UNKNOWN']
        self.assertEqual(x['priced_count'],len(priced))
        self.assertEqual(x['unknown_count'],len(removed))
        self.assertAlmostEqual(x['stress_pnl'],sum(o['pnl'] for o in priced+removed))
        self.assertEqual(x['unknown_by_reason'],{'not_recorded':len(removed)} if removed else {})
        for o in orders:
            if o['buy']:
                self.assertEqual(o['buy']-o['signal'],2)
                self.assertTrue(o['end']>o['buy'])
                self.assertEqual(o['reviews'][-1]['action'],'SELL')

class StrictPaperRegressionTests(unittest.TestCase):
    def make_agent(self):
        return Agent(Mock(),paper_policy='strict_one_position')

    def test_pump_late_ingestion_cannot_fill_expired_buy(self):
        import base64,struct
        from feed import PROGRAM,TAG,trades
        payload=TAG+struct.pack('<32sQQ?32sqQQ',b'a'*32,10**9,10**6,True,b'b'*32,
                                102,40*10**9,10**14)
        logs=[f'Program {PROGRAM} invoke [1]',
              'Program data: '+base64.b64encode(payload).decode(),
              f'Program {PROGRAM} success']
        # A trade stamped at due time (102) is only available to the app in 103.
        m,row=next(trades(logs,103,103.1))
        self.assertEqual(row[0],103)
        a=self.make_agent()
        a.live(100,{m:bucket(100)['m']})
        self.assertEqual(a.p['due'],102)
        a.live(101,{})
        a.live(102,{})
        self.assertEqual(a.events,[[102,'CANCEL',m,0]])
        a.live(103,{m:[row]})
        self.assertFalse(any(event[1]=='BUY' for event in a.events))
        self.assertEqual(a.book[0]['kind'],'CANCEL')
        self.assertEqual((a.cash,a.locked),(20.,0.))

    def test_unpriced_deadline_keeps_lock_and_blocks_later_new_mint(self):
        a=self.make_agent()
        with patch('agent.review',return_value=dict(action='SELL',age=0)):
            for t in range(3): a.live(t,bucket(t))
            for t in range(3,6): a.live(t,{})
            a.live(6,{'new':bucket(6)['m']})
            self.assertEqual(a.events,[[6,'UNKNOWN','m',-.5]])
            a.live(7,{'new':bucket(7)['m'],'m':bucket(7)['m']})
        self.assertEqual(a.events,[])  # Old mint arrived too late; new mint cannot consume the slot.
        self.assertEqual(len(a.book),1)
        self.assertIsNone(a.book[0]['proceeds'])
        self.assertGreater(a.unresolved['qty'],0)
        self.assertEqual(a.unresolved['mint'],'m')
        self.assertEqual(a.losses,0)
        s=a.summary()
        self.assertTrue(s['open_order'])
        self.assertEqual(s['execution']['priced_count'],0)
        self.assertEqual(s['execution']['unknown_by_reason'],{'quote_deadline':1})
        self.assertEqual(s['execution']['free_cash'],19.5)
        self.assertEqual(s['execution']['unresolved_cost_basis'],.5)
        self.assertEqual(s['execution']['unresolved_reason'],'quote_deadline')
        self.assertAlmostEqual(s['dd'],.025)
        self.assertEqual((s['net'],s['execution']['stress_pnl']),(0.,-.5))

    def test_cash_plus_locked_reconciles_net_priced_proceeds_and_fees(self):
        from test_oracle_parity import manual_pnl
        a=self.make_agent()
        with patch('agent.review',return_value=dict(action='SELL',age=0)):
            for t in range(3): a.live(t,bucket(t))
            self.assertEqual((a.cash,a.locked),(19.5,.5))
            self.assertEqual(a.cash+a.locked,20.)
            # Only the t=4 quote is available; priced there, never backdated to exit_due t=3.
            a.live(3,{})
            a.live(4,{'m':[(4,'user',False,1.,48.,.9e8)]})
        self.assertEqual(a.book[0]['end'],4)
        self.assertEqual(a.book[0]['kind'],'SELL')
        self.assertAlmostEqual(a.book[0]['proceeds'],.5+manual_pnl(.5),places=11)
        self.assertEqual(a.locked,0.)
        x=a.summary()['execution']
        self.assertAlmostEqual(a.cash+a.locked,20.+x['known_pnl'],places=11)
        self.assertAlmostEqual(a.summary()['net'],manual_pnl(.5),places=11)
        self.assertEqual(x['unknown_count'],0)


class RuntimeTests(unittest.TestCase):
    def test_live_snapshot_exposes_unknown_reserve(self):
        import feed
        m=Monitor()
        m.agents[20].nets=Mock()
        from controls import configure
        before=configure({})
        try:
            configure(dict(profile=20,hold=0,delay=2,paused=False))
            with patch('agent.review',return_value=dict(action='SELL',age=0)):
                for t in range(3): m.advance(t,bucket(t))
                for t in range(3,6): m.advance(t,{})
                m.advance(6,{'new':bucket(6)['m']})
            summary=json.loads(feed.snapshot)['summary']
            self.assertTrue(summary['open_order'])
            self.assertEqual(summary['signals'],1)
            self.assertEqual(summary['execution']['free_cash'],19.5)
            self.assertEqual(summary['execution']['unresolved_cost_basis'],.5)
            self.assertEqual(summary['execution']['unresolved_reason'],'quote_deadline')
        finally: configure(before)

    def test_isolated_profiles(self):
        from controls import configure,apply
        m=Monitor()
        try:
            configure(dict(profile=100,hold=10,paused=True))
            m.advance(5,bucket(5))
            self.assertEqual(m.a.cash,100)
            self.assertEqual(m.a.sizes,[2.5,3.75,5.])
            self.assertEqual(m.a.note,'PAUSE')
            self.assertEqual(m.agents[20].cash,20)
        finally:configure(dict(profile=20,hold=0,paused=False))
    def test_reject_invalid_settings(self):
        from controls import configure
        before=configure({})
        for bad in [dict(profile=200),dict(fill=101),dict(losses=0),dict(paused=1),dict(dd=float('nan'))]:
            with self.assertRaises(ValueError):configure(bad)
        self.assertEqual(configure({}),before)
