import base64
import hashlib
from pathlib import Path
import sqlite3
import struct
import tempfile
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np
import feed
from agent import K
from research.feedback_train.bridge import Bridge, Consumer, QUEUE_SIZE, verify_quote
from research.feedback_train.shadow import NS, Shadow
from research.sol_provenance.prove_quote import PUMP, USDC, WSOL, ZERO
from research.sol_provenance.test_prove_quote import MINT, SIG, enc, rpc, swap


WALL = 100


def packet(rx, slot=11, usd=False, *, x=30, direction='buy'):
    sig = enc(hashlib.sha512(str(slot).encode()).digest())
    update = feed.TAG + struct.pack('<32sQQ?32sqQQ', bytes(range(32)), 100, 100,
                        direction=='buy', bytes(range(1,33)), WALL, int(x*1e9), int(1e9*1e6))
    result=rpc([swap(USDC if usd else WSOL, direction=direction)])
    tx=result['result']; tx['slot']=slot; tx['transaction']['signatures']=[sig]
    tx['meta']['logMessages'].insert(1,'Program data: '+base64.b64encode(update).decode())
    return (rx, WALL, slot, sig, tx['meta']['logMessages'][:]), result


class Clock:
    def __init__(self):
        self.now=2*NS
    def __call__(self):
        self.now+=10
        return self.now


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store=Shadow(Path(self.directory.name)/'separate.sqlite','local-clock')
        self.addCleanup(self.store.close)
        self.clock=Clock()
        self.responses={}
        self.flag=Event()
        self.consumer=Consumer(self.store,MINT,self.responses.get,self.clock,self.flag)
        self.consumer.handle('online',None)
        self.push_quote(11)

    def push_quote(self,slot,**kwargs):
        now=kwargs.pop('received',self.clock())
        data,response=packet(now,slot,**kwargs)
        self.responses[data[3]]=response
        self.consumer.handle('quote',data)

    def wait(self):
        self.consumer.handle('decision',(self.clock(),[1.0], 'b'*64,'c'*64,20))

    def test_wait_to_priced(self):
        self.wait()
        d=dict(self.store.db.execute('SELECT * FROM trials').fetchone())
        self.clock.now=d['due']+1
        self.push_quote(12)
        d=dict(self.store.db.execute('SELECT * FROM trials').fetchone())
        self.assertEqual(d['state'],'open')
        self.clock.now=d['due']+1
        self.push_quote(13,x=33,direction='sell')
        d=dict(self.store.db.execute('SELECT * FROM trials').fetchone())
        self.assertEqual(d['state'],'priced')
        self.assertGreater(d['net_usd'],0)
        self.assertNotEqual(d['entry_quote'],d['exit_quote'])

    def test_unknown_stale_non_sol_and_gaps(self):
        for label in ('stale','pruned','late','USDC','mismatched transaction','overflow','disconnected'):
            self.responses.clear()
            with self.subTest(label=label):
                self.flag.clear()
                self.consumer.handle('online',None)
                self.push_quote(20)
                self.wait()
                self.clock.now+=NS
                if label=='stale': self.push_quote(21,received=self.clock.now-2*NS)
                elif label=='USDC': self.push_quote(21,usd=True)
                elif label=='overflow':
                    self.flag.set(); self.consumer.handle('watermark',None)
                elif label=='disconnected': self.consumer.handle('offline',None)
                else:
                    data,response=packet(self.clock(),21)
                    if label=='late':
                        self.responses[data[3]]=response
                        def delayed(sig):
                            self.clock.now+=2*NS
                            return self.responses[sig]
                        with patch.object(self.consumer,'lookup',delayed):
                            self.consumer.handle('quote',data)
                    elif label=='pruned': self.consumer.handle('quote',data)
                    else:
                        response['result']['slot']+=1
                        self.responses[data[3]]=response
                        self.consumer.handle('quote',data)
                row=dict(self.store.db.execute('SELECT * FROM trials ORDER BY action_ns DESC').fetchone())
                self.assertEqual(row['state'],'gap_before_entry')
                self.assertIsNone(row['net_usd'])

    def test_absence_watermark_does_not_invent_sale(self):
        self.wait()
        self.clock.now+=3*NS
        self.consumer.handle('watermark',None)
        self.assertEqual(self.store.status(),{'entry_unfilled':1})

    def test_missing_sale_after_entry(self):
        self.wait()
        due=self.store.db.execute('SELECT due FROM trials').fetchone()[0]
        self.clock.now=due+1; self.push_quote(12)
        self.clock.now+=20*NS; self.consumer.handle('watermark',None)
        self.assertEqual(self.store.status(),{'exit_unpriced':1})
        self.assertIsNone(self.store.db.execute('SELECT net_usd FROM trials').fetchone()[0])

    def test_same_clock_rejects_mismatched_times(self):
        self.consumer.handle('decision',(self.clock.now+100000,[1.],'a'*64,'b'*64,20))
        self.assertEqual(self.store.status(),{})
        self.push_quote(15,received=self.clock.now+100000)
        self.assertEqual(self.store.status(),{})

    def test_wait_funnel_is_frozen_before_positive_or_negative_exit(self):
        def replay(tag, exit_x):
            with tempfile.TemporaryDirectory() as tmp:
                store=Shadow(Path(tmp)/'wait.sqlite','controlled')
                self.addCleanup(store.close)
                clock=Clock(); responses={}
                con=Consumer(store,MINT,responses.get,clock,Event())
                def wait():
                    con.handle('decision',(clock(),[1.0], 'b'*64,'c'*64,20))
                def quote(slot,x=30,direction='buy'):
                    data,r=packet(clock(),slot,x=x,direction=direction)
                    responses[data[3]]=r; con.handle('quote',data)
                def snapshot():
                    return [tuple(r) for r in store.db.execute(
                        'SELECT state, entry_quote IS NOT NULL, exit_quote IS NOT NULL, net_usd '
                        'FROM trials ORDER BY action_ns')]
                con.handle('online',None)
                clock.now=2*NS+100_000; wait()  # No proof yet, but an explicit WAIT happened.
                clock.now=2*NS+200_000; quote(10)
                clock.now=2*NS+300_000; wait()
                clock.now=2*NS+400_000; wait()  # One admission, the other blocked.
                before=snapshot()
                self.assertEqual([r[0] for r in before], ['gap_at_decision','pending','capacity_blocked'])
                self.assertTrue(all(r[1:] == (0,0,None) for r in before))
                clock.now=3*NS+250_000_000; quote(11)
                clock.now=3*NS+260_000_000; wait()  # First probe is open.
                clock.now=19*NS+500_000_000; quote(12,exit_x,'sell')
                rows=snapshot()
                self.assertEqual(store.coverage(),dict(observed_wait=4,rejected=3,admitted=1,priced=1,
                    by_state={'gap_at_decision':1,'capacity_blocked':2,'priced':1}),tag)
                self.assertTrue(all((r[1],r[2],r[3]) == (0,0,None) for r in rows if r[0]!='priced'))
                return [r[:3] for r in rows], next(r[3] for r in rows if r[0]=='priced')
        winners, up=replay('up',40); losers, down=replay('down',20)
        self.assertEqual(winners,losers)
        self.assertGreater(up,0); self.assertLess(down,0)

    def test_delayed_decision_cannot_benefit_from_later_recovery_or_exit(self):
        self.consumer.handle('offline',None); self.consumer.handle('online',None)
        before_proof=self.clock()
        self.push_quote(20)
        self.consumer.handle('decision',(before_proof,[1.],'a'*64,'b'*64,20))
        self.wait()
        self.clock.now=self.store.db.execute("SELECT due FROM trials WHERE state='pending'").fetchone()[0]+1
        self.push_quote(21)
        self.clock.now=self.store.db.execute("SELECT due FROM trials WHERE state='open'").fetchone()[0]+1
        before_exit=self.clock()
        self.push_quote(22,direction='sell')
        self.consumer.handle('decision',(before_exit,[1.],'a'*64,'b'*64,20))
        self.assertEqual(self.store.status(),{'gap_at_decision':1,'capacity_blocked':1,'priced':1})

    def test_overflow_preserves_wait_denominator_and_does_not_price(self):
        with patch('research.feedback_train.bridge.Thread.start'):
            bridge=Bridge(MINT,Path(self.directory.name)/'unused.sqlite')
        self.consumer.poisoned=bridge.poisoned
        for _ in range(QUEUE_SIZE):
            bridge.queue_event('watermark')
        for _ in range(2):
            bridge.queue_event('decision',(self.clock(),[1.],'a'*64,'b'*64,20))
            bridge.queue_event('quote',None)   # Suppressed, no lookup or price.
        self.assertTrue(bridge.poisoned.is_set())
        while not bridge.queue.empty():
            self.consumer.handle(*bridge.queue.get_nowait())
        self.assertEqual(self.store.coverage()['observed_wait'],2)
        self.assertEqual(self.store.status(),{'gap_at_decision':2})

    def test_stale_wait_is_explicit_not_a_new_trial(self):
        obs=self.clock()
        self.clock.now+=2*NS
        self.consumer.handle('decision',(obs,[1.],'a'*64,'b'*64,20))
        self.assertEqual(self.store.status(),{'late_at_ingress':1})
        self.assertEqual(tuple(self.store.db.execute(
            'SELECT due,deadline,qty,entry_quote,exit_quote,net_usd FROM trials').fetchone()),(None,)*6)

    def test_exact_quote(self):
        data,response=packet(self.clock(),21)
        self.assertIsNotNone(verify_quote(MINT,data,response))
        response['result']['meta']['logMessages'].append('changed')
        self.assertIsNone(verify_quote(MINT,data,response))

    def test_monitor_only_exact_wait_and_no_mutation(self):
        class Captured:
            diagnostic='test'
            def __init__(self):self.rows=[]
            def queue_event(self,*event):self.rows.append(event)
        tape=Captured()
        with patch.dict('os.environ',{'CENTED_SESSION_DIR':self.directory.name}), patch('builtins.print'):
            baseline=feed.Monitor(MINT)
            observed=feed.Monitor(MINT,wait_shadow=tape)
        for mon in (baseline,observed):
            for a in mon.agents.values():
                a.nets.forecast=lambda X:(np.zeros((len(X),3*K+2)),np.zeros((len(X),4)))
            mon.status='На связи'
        t=int(time.time())
        bucket={MINT:[(t,ZERO,True,0.01,30.,1e9)]}
        for mon in (baseline,observed):mon.advance(t,bucket)
        self.assertEqual(len([v for v in tape.rows if v[0]=='decision']),1)
        self.assertEqual(baseline.a.summary(),observed.a.summary())
        self.assertEqual(baseline.weight_hashes,observed.weight_hashes)
        for mon in (baseline,observed):mon.advance(t+1,{})
        self.assertEqual(len([v for v in tape.rows if v[0]=='decision']),1)


if __name__=='__main__':
    unittest.main()
