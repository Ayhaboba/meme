"""Local-only causality and full production CLI tests (no public RPC or orders)."""
import asyncio
import base64
import hashlib
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time
import unittest
from urllib.request import urlopen

import feed
from research.causal_clock.gate import stage_at
from research.causal_clock.live import LiveQuotes, complete_trace, trusted_transport
from research.sol_provenance.prove_quote import PUMP,USDC,WSOL,ZERO

MINT=feed.address(bytes(range(32)))


def sample(wall, slot=11, asset=WSOL, nonce=None):
    sig=feed.address(hashlib.sha512(str((slot,nonce)).encode()).digest())
    raw=feed.TAG+struct.pack('<32sQQ?32sqQQ',bytes(range(32)),100_000,20_000_000,True,bytes(range(1,33)),wall,30_000_000_000,180_000_000_000)
    logs=[f'Program {PUMP} invoke [1]','Program data: '+base64.b64encode(raw).decode(),f'Program {PUMP} success']
    ac=[ZERO]*27; ac[1],ac[2],ac[10]=MINT,asset,feed.address(bytes(range(1,33)))
    ix={'programId':PUMP,'accounts':ac,'data':feed.address(bytes.fromhex('b817ee6167c5d33d')+bytes(16))}
    rpc={'id':1,'result':{'slot':slot,'meta':{'err':None,'innerInstructions':[],'logMessages':logs},
                    'transaction':{'signatures':[sig],'message':{'instructions':[ix]}}}}
    return sig, logs, rpc


class Clock:
    run_id='a'*32
    def __init__(self):self.n=0;self.wall=100.1
    def stamp(self):self.n+=100;return [self.run_id,self.n]


class ManualLoop:
    def __init__(self):self.jobs=[]
    def run_in_executor(self,executor,fn,*args):
        class Work:
            def add_done_callback(self,cb):self.cb=cb
            def result(self):return self.value
        w=Work();w.compute=lambda:setattr(w,'value',fn(*args));w.publish=lambda:w.cb(w)
        self.jobs.append(w);return w


class CausalIntegration(unittest.TestCase):
    def setUp(self):
        self.clock=Clock();self.loop=ManualLoop();self.rpc={}
        self.book=LiveQuotes(self.rpc.get,clock=self.clock,wall=lambda:self.clock.wall)
        self.addCleanup(self.book.shutdown)
    def add(self,slot=11,asset=WSOL,nonce=None):
        sec=int(self.clock.wall);sig,logs,r=sample(sec,slot,asset,nonce);self.rpc[sig]=r
        rx=self.clock.stamp();ticks=list(feed.trades(logs,sec));decoded=self.clock.stamp()
        self.book.add(self.loop,ticks,(rx[1],sec,slot,sig,logs),rx,decoded)
        return self.loop.jobs[-1]
    def close(self,t=100):
        self.clock.wall=t+1.02
        return self.book.close_tick(t)
    def test_decoded_and_verified_but_not_delivered(self):
        w=self.add();w.compute()  # worker has proof, policy has not received it
        b,r=self.close();self.assertFalse(b);self.assertEqual(r['quotes'][0]['stage'],'decoded')
        self.assertEqual(r['rejected'],{'proof_pending':1});before=json.dumps(r)
        w.publish();b,next_report=self.close(101)
        self.assertFalse(b);self.assertEqual(before,json.dumps(r));self.assertEqual(next_report['followups'][0]['reason'],'completed_after_close')
    def test_accepted_requires_four_strictly_ordered_marks(self):
        w=self.add();w.compute();w.publish();b,r=self.close();q=r['quotes'][0]
        self.assertEqual(len(b[MINT]),1);self.assertEqual(r['admitted'],1)
        marks=[q[k] for k in ('received','decoded','proof_ready','published')]+[r['decision']]
        self.assertEqual([m[0] for m in marks],[self.clock.run_id]*5)
        self.assertTrue(all(a[1]<b[1] for a,b in zip(marks,marks[1:])))
        self.assertEqual(stage_at(q,q['published']),'verified_not_published')
    def test_unknown_asset_or_mismatched_response_stays_unknown(self):
        w=self.add(asset=USDC);w.compute();w.publish();b,r=self.close();self.assertFalse(b)
        self.assertEqual(r['quotes'][0]['proof_ready'],None);self.assertEqual(r['admitted'],0)
        w=self.add(slot=15);self.rpc.clear();w.compute();w.publish();b,r=self.close(101)
        self.assertFalse(b);self.assertEqual(r['rejected'],{'finalized_transaction_unavailable':1})
    def test_gap_and_stalled_tick(self):
        w=self.add();w.compute();self.book.disconnect();w.publish();b,r=self.close();self.assertFalse(b)
        self.assertEqual(r['rejected'],{'connection_gap':1})
        w=self.add(slot=12);w.compute();w.publish();self.clock.wall=108.0;b,r=self.book.close_tick(101)
        self.assertFalse(b);self.assertEqual(r['rejected'],{'stale_decision_tick':1})
    def test_publication_outside_original_second(self):
        w=self.add();w.compute();self.clock.wall=101.001;w.publish();b,r=self.close();self.assertFalse(b)
        self.assertEqual(r['rejected'],{'outside_observation_second':1});self.assertEqual(r['quotes'][0]['stage'],'quote_ready')
    def test_budget_and_unordered_slot_do_not_vanish(self):
        a=self.add();b=self.add(slot=12);self.add(slot=13);self.assertEqual(len(self.loop.jobs),2)
        a.compute();a.publish();b.compute();b.publish();_,r=self.close()
        self.assertEqual((r['observed'],r['admitted'],sum(r['rejected'].values())),(3,0,3))
        a=self.add(slot=14);a.compute();a.publish();self.add(slot=14,nonce='tie');_,r=self.close(101)
        self.assertEqual(r['rejected'],{'ambiguous_slot':2})
    def test_cross_tick_slot_regression_is_not_new_quote(self):
        a=self.add(slot=17);a.compute();a.publish();self.close();self.add(slot=16);b,r=self.close(101)
        self.assertFalse(b);self.assertEqual(r['rejected'],{'regressed_slot':1})
    def test_scanner_keeps_chart_even_without_policy_focus(self):
        mon=feed.Monitor();_,logs,_=sample(100);ticks=[row for _,row in feed.trades(logs,100)]
        mon.advance(100,{},chart_bucket={MINT:ticks},curve_clock=None)
        state=json.loads(feed.snapshot)
        self.assertEqual((state['focus'],state['focus_kind']),(MINT,'last_observation'))
        self.assertEqual((len(state['points']),state['trades'],state['summary']['evaluated']),(1,1,0))
    def test_untrusted_remote_transport_denies_without_io(self):
        self.assertTrue(trusted_transport('https://example.test/','https','http'))
        self.assertTrue(trusted_transport('http://127.0.0.1:8765','https','http'))
        self.assertFalse(trusted_transport('http://example.test/','https','http'))
        self.book.trusted=False;sig,logs,_=sample(100);rx=self.clock.stamp();ticks=list(feed.trades(logs,100))
        self.book.add(self.loop,ticks,(rx[1],100,11,sig,logs),rx,self.clock.stamp())
        _,r=self.close();self.assertEqual(self.loop.jobs,[]);self.assertEqual(r['rejected'],{'untrusted_transport':1})
    def test_failed_or_truncated_ancestors(self):
        _,logs,_=sample(100)
        self.assertTrue(complete_trace(logs));self.assertFalse(complete_trace(logs[:-1]));self.assertFalse(complete_trace(logs+['Log truncated']))
        self.assertFalse(complete_trace(['Program outer invoke [1]',logs[0].replace('[1]','[2]'),*logs[1:],'Program outer failed: rollback']))


class LiveCLI(unittest.IsolatedAsyncioTestCase):
    async def test_real_launcher_chart_has_two_policy_has_one(self):
        from websockets.asyncio.server import serve
        rpc_rows={};calls=[];sent=asyncio.Event();root=Path(__file__).parent
        class HTTP(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                b=json.loads(self.rfile.read(int(self.headers['content-length'])));calls.append(b)
                data=json.dumps(rpc_rows.get(b['params'][0],{'id':1,'result':None})).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        http=ThreadingHTTPServer(('127.0.0.1',0),HTTP);threading.Thread(target=http.serve_forever,daemon=True).start()
        async def handler(ws):
            req=json.loads(await ws.recv());self.assertEqual(req['method'],'logsSubscribe')
            await ws.send(json.dumps(dict(id=1,result=12)))
            for i,denom in enumerate([WSOL,USDC],1):
                # Give the first positive fixture almost one full second. No reliance on market timing.
                await asyncio.sleep(1.08-(time.time()%1));now=int(time.time());sig,logs,r=sample(now,30+i,denom);rpc_rows[sig]=r
                await ws.send(json.dumps({'method':'logsNotification','params':{'subscription':12,'result':{'context':{'slot':30+i},'value':{'signature':sig,'err':None,'logs':logs}}}}))
            sent.set();await ws.wait_closed()
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        try:
            async with serve(handler,'127.0.0.1',0) as ws,asyncio.timeout(22):
                with tempfile.TemporaryDirectory() as tmp:
                    env=dict(os.environ,SOLANA_WS='ws://127.0.0.1:'+str(ws.sockets[0].getsockname()[1]),SOLANA_HTTP='http://127.0.0.1:'+str(http.server_port),CENTED_SESSION_DIR=tmp,no_proxy='127.0.0.1',NO_PROXY='127.0.0.1')
                    cmd=['bash','run.sh','--live','--mint',MINT,'--port',str(port),'--no-browser']
                    proc=await asyncio.create_subprocess_exec(*cmd,cwd=root,env=env,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
                    try:
                        await asyncio.wait_for(sent.wait(),12)
                        def get():
                            with urlopen(f'http://127.0.0.1:{port}/live',timeout=1) as resp:return json.load(resp)
                        for _ in range(50):
                            state=await asyncio.to_thread(get)
                            if state.get('trades')==2:break
                            await asyncio.sleep(.1)
                        diag=state['diagnostics']['curve_quote_gate'];self.assertEqual((diag['observed'],diag['admitted'],diag['rejected']),(2,1,1))
                        self.assertEqual((state['trades'],len(state['points']),state['summary']['evaluated']),(2,2,1))
                        self.assertEqual([x['method'] for x in calls],['getTransaction']*2)
                        self.assertTrue(all(x['params'][1]['commitment']=='finalized' for x in calls))
                        records=[json.loads(line) for line in next(Path(tmp).glob('*.jsonl')).read_text().splitlines()]
                        ticks=[r for r in records if r.get('curve_clock',{}) and r['curve_clock']['observed']]
                        self.assertEqual([len(r['trades']) for r in ticks],[1,0])
                        first=ticks[0]['curve_clock'];self.assertEqual(stage_at(first['quotes'][0],first['decision']),'quote_ready')
                        self.assertIsNone(ticks[1]['curve_clock']['quotes'][0]['proof_ready'])
                    finally:
                        if proc.returncode is None:proc.terminate()
                        await proc.communicate()
        finally:
            await asyncio.to_thread(http.shutdown);http.server_close()
