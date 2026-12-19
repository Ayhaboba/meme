"""Deterministic public-IDL fixtures: no network or private trading data."""
import asyncio
import base64
import json
import os
import struct
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import pumpswap as s

# Synthetic 6-decimal token, WSOL, pool and user; fields follow pump_amm.json.
TOKEN = bytes(range(1,33)); TARGET = s.address(TOKEN); PKEY = bytes([77])*32
P = s.address(PKEY); A = '123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
WSOL = (lambda n: n.to_bytes(32,'big'))(sum(A.index(c)*58**i for i,c in enumerate(s.WSOL[::-1])))


def payload(side, ts, base=2_000_000, quote=30_000_000, pool=PKEY):
    fields = [ts,base,99,1,1,10**11,3*10**10,quote,20,1,10,1,quote,quote]
    return side+struct.pack('<q13Q',*fields)+pool+bytes([4])*32+bytes(256)

def frame(raw,pid=s.PROGRAM):
    return ['Program '+pid+' invoke [1]', 'Program data: '+base64.b64encode(raw).decode(), 'Program '+pid+' success']

def account(data, owner):
    return {'owner':owner,'executable':False,'data':[base64.b64encode(data).decode(),'base64']}

def accounts(base=TOKEN,quote=WSOL,dec=6):
    pool=s.POOL+b'\x00'*35+base+quote+bytes(150)
    mint=bytearray(82);mint[44:46]=bytes([dec,1])
    return [account(pool,s.PROGRAM),account(mint,sorted(s.TOKENS)[0])]

class DecodeTests(unittest.TestCase):
    def test_tags_and_schema(self):
        for side in [s.BUY,s.SELL]:self.assertEqual(s.events(frame(payload(side,5)),5),[(P,side==s.BUY,2000000,30000000)])
    def test_program_errors(self):
        raw=payload(s.BUY,1); logs=frame(raw)
        for bad in [frame(raw,'other'),logs[:-1],logs[:-1]+['Program '+s.PROGRAM+' failed: 1'],frame(raw[:150]),frame(payload(s.BUY,75)),frame(payload(s.SELL,10,0))]:
            self.assertEqual(s.events(bad,5),[])
        nested=['Program outer invoke [1]','Program inner invoke [2]']+[logs[0].replace('[1]','[3]'),*logs[1:]]+['Program inner failed: rollback','Program outer success']
        self.assertEqual(s.events(nested,5),[])
    def test_pool_identity(self):
        self.assertEqual(s.pool_pair(accounts(),TARGET),(True,6)); self.assertEqual(s.pool_pair(accounts(WSOL,TOKEN,8),TARGET),(False,8))
        pairs=accounts();pairs[0]['owner']='other';self.assertIsNone(s.pool_pair(pairs,TARGET))
        self.assertIsNone(s.pool_pair(accounts(quote=bytes(32)),TARGET));self.assertIsNone(s.pool_pair(accounts(),P))
        for invalid in [account(bytes(82),next(iter(s.TOKENS))),account(bytes(165),next(iter(s.TOKENS)))]:
            self.assertIsNone(s.pool_pair([accounts()[0],invalid],TARGET))
    def test_prices_gap_and_pinned_pool(self):
        from collections import Counter
        m=s.Market(TARGET,'wss://example.test',Counter())
        m._add(P,(True,6),(10,1,True,2_000_000,30_000_000))
        m._add(P,(True,6),(10,3,False,4_000_000,40_000_000))
        m._add('other',(True,6),(11,4,True,1,1))
        m._add(P,(True,6),(13,5,True,4_000_000,100_000_000))
        self.assertEqual([x[0] for x in m.points()],[10,13]); self.assertEqual(m.points()[0][:5],[10,10_000_000,15_000_000,15_000_000,10_000_000]); self.assertAlmostEqual(m.points()[0][5],.07)
        self.assertEqual(m.diag['amm_other_pool_trades'],1)
        r=s.Market(TARGET,'wss://example.test',Counter());r._add(P,(False,8),(10,1,True,20_000_000,4_000_000));self.assertEqual(r.points()[0][1],500_000_000);self.assertEqual(r.diag['amm_sell'],1)
    def test_network_derivation(self):
        from unittest.mock import patch
        with patch.dict(os.environ,clear=True):self.assertEqual(s.http_endpoint('wss://host:8787/path?key=a'),'https://host:8787/path?key=a')

class CLITest(unittest.IsolatedAsyncioTestCase):
    async def test_real_launcher_with_mock_rpc(self):
        from websockets.asyncio.server import serve
        observed=[]; sent=asyncio.Event(); pub=Path(__file__).parent
        class RPC(BaseHTTPRequestHandler):
            def log_message(self,*a):pass
            def do_POST(self):
                b=json.loads(self.rfile.read(int(self.headers['content-length'])))
                observed.append(b); out=json.dumps({'jsonrpc':'2.0','id':b['id'],'result':{'context':{'slot':123},'value':accounts()}}).encode()
                self.send_response(200);self.send_header('Content-Length',str(len(out)));self.end_headers();self.wfile.write(out)
        http=ThreadingHTTPServer(('127.0.0.1',0),RPC);threading.Thread(target=http.serve_forever,daemon=True).start()
        async def handler(ws):
            req=json.loads(await ws.recv());self.assertEqual(req['params'][0],{'mentions':[TARGET]});await ws.send(json.dumps(dict(jsonrpc='2.0',id=1,result=12)))
            now=int(time.time())
            for i,(tag,base,qt,sig,err) in enumerate([(s.BUY,2_000_000,30_000_000,'s1',None),(s.SELL,2_000_000,40_000_000,'s2',None),(s.SELL,2_000_000,40_000_000,'s2',None),(s.BUY,1,1,'failed',{'err':1})]):
                value=dict(signature=sig,err=err,logs=frame(payload(tag,now,base,qt)))
                await ws.send(json.dumps(dict(jsonrpc='2.0',method='logsNotification',params={'subscription':12,'result':{'context':{'slot':123},'value':value}})))
            sent.set();await ws.wait_closed()
        import socket
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        try:
            async with serve(handler,'127.0.0.1',0) as ws, asyncio.timeout(16):
                with tempfile.TemporaryDirectory() as tmp:
                    env=dict(os.environ,SOLANA_WS='ws://127.0.0.1:'+str(ws.sockets[0].getsockname()[1]),SOLANA_HTTP='http://127.0.0.1:'+str(http.server_port),CENTED_SESSION_DIR=tmp,NO_PROXY='localhost,127.0.0.1',no_proxy='localhost,127.0.0.1')
                    proc=await asyncio.create_subprocess_exec('bash','run.sh','--live','--mint',TARGET,'--port',str(port),'--no-browser',cwd=pub,env=env,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
                    try:
                        await asyncio.wait_for(sent.wait(),8)
                        def get():
                            with urlopen(f'http://127.0.0.1:{port}/live',timeout=1) as resp:return json.load(resp)
                        for _ in range(40):
                            try:d=await asyncio.to_thread(get)
                            except OSError:d={}
                            if d.get('market_source')=='PumpSwap':break
                            await asyncio.sleep(.12)
                        self.assertEqual(d['market_source'],'PumpSwap');self.assertEqual(d['focus'],TARGET)
                        self.assertEqual(d['diagnostics']['amm_buy'],1);self.assertEqual(d['diagnostics']['amm_sell'],1);self.assertEqual(d['diagnostics']['notifications'],4)
                        self.assertEqual(d['trades'],2);self.assertEqual(d['summary']['evaluated'],0);self.assertEqual(d['book'],[])
                        self.assertEqual(d['points'][-1][1],20_000_000);self.assertAlmostEqual(sum(b[5] for b in d['points']),.07)
                        self.assertEqual(len(observed),1);self.assertEqual(observed[0]['method'],'getMultipleAccounts');self.assertEqual(observed[0]['params'][0],[P,TARGET]);self.assertEqual(observed[0]['params'][1]['minContextSlot'],123)
                        self.assertTrue(list(Path(tmp).glob('*.jsonl')))
                    finally:
                        if proc.returncode is None:proc.terminate()
                        await proc.communicate()
        finally:
            await asyncio.to_thread(http.shutdown);http.server_close()
