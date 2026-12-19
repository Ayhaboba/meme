from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from bridge import handler, read_records

MINT = 'So11111111111111111111111111111111111111112'  # fixture ID only
PAIR = 'F9pY3YEQAkZwqPf7rymEgE9RWXcwtseQuBcc8Fwmpump'  # fixture route only
OTHER = '11111111111111111111111111111111'
SESSION = 'a' * 32
TOKEN = 'b' * 64


def fixture(path, *, admitted=1, stale=False, n=1):
    ts = int(time.time()) - (120 if stale else 1)
    rows = [dict(type='session', session_id=SESSION, mint=MINT)]
    for k in range(n):
        rows.append(dict(type='tick', t=ts, recorded_ns=ts * 10**9 + k, config={'profile':20},
                         profiles={'20':dict(action='SIGNAL', events=[[ts,'SIGNAL',MINT,0.75]])},
                         curve_clock=dict(schema=1,observed=1,admitted=admitted,quotes=[dict(signature='REMOVE_ME')]),
                         trades=[[ts,'REMOVE_WALLET',True,0.003,30.2,12e6]] if admitted else []))
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    return path


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = fixture(Path(self.temp.name) / 'fixture.jsonl', n=34)

    def tearDown(self):
        self.temp.cleanup()

    def test_paged_exactly_once(self):
        a = read_records(self.path, 0, '')
        b = read_records(self.path, a['cursor'],SESSION)
        self.assertTrue(a['more'])
        self.assertEqual(len(a['rows']),32)
        self.assertFalse(b['more'])
        self.assertEqual(len(b['rows']),2)
        self.assertEqual(read_records(self.path,b['cursor'],SESSION)['rows'],[])

    def test_partial_does_not_advance(self):
        a = read_records(self.path, 0, '')
        b = read_records(self.path,a['cursor'],SESSION)
        with self.path.open('a') as f: f.write('{"type":"tick"}')
        c = read_records(self.path,b['cursor'],SESSION)
        self.assertEqual(c['cursor'],b['cursor'])

    def test_untrusted_cursors_and_rotation(self):
        for cursor, session in ((10, SESSION), (100, ''), (0,'e'*32)):
            with self.assertRaises(ValueError):
                read_records(self.path,cursor,session)

    def test_true_signal_and_private_fields_removed(self):
        row=read_records(self.path,0,'')['rows'][0]
        self.assertEqual(row['events'][0]['kind'],'SIGNAL')
        self.assertEqual(row['events'][0]['class_'],'decision')
        self.assertGreater(row['trades'][0]['marginal_sol_per_token'],0)
        self.assertNotIn('REMOVE_', json.dumps(row))

    def test_partial_or_mismatched_causal_rows_fail_closed(self):
        original=self.path.read_text().splitlines()
        for change in ('partial','wrong_observed','wrong_admitted'):
            tick=json.loads(original[1])
            if change=='partial':
                tick['trades'].append(['bad'])
                tick['curve_clock'].update(admitted=2,observed=2)
            elif change=='wrong_observed':tick['curve_clock']['observed']=0
            else: tick['curve_clock']['admitted']=2
            self.path.write_text(original[0]+'\n'+json.dumps(tick)+'\n')
            row=read_records(self.path,0,'')['rows'][0]
            self.assertEqual(row['market_status'],'no_proven_quote')
            self.assertEqual(row['events'],[])
            self.assertEqual(row['trades'],[])

    def test_exit_request_then_unknown_never_looks_like_sale(self):
        original=self.path.read_text().splitlines()
        tick=json.loads(original[1])
        templates=[('EXIT_REQUEST','SELL',False), (None,'SELL',False),
                   ('UNKNOWN','UNKNOWN',False),('SELL','HOLD',True),('BUY','SELL',True),
                   ('SIGNAL','SIGNAL',False)]
        output=[original[0]]
        for k, (event,note,proved) in enumerate(templates):
            t=tick['t']+k
            row={**tick,'t':t,'profiles':{'20':{'action':note,'events':[[t,event,MINT,-0.75]] if event else []}}}
            if not proved: row.update(trades=[], curve_clock={'schema':1,'admitted':0})
            output.append(json.dumps(row))
        self.path.write_text('\n'.join(output)+'\n')
        rows=read_records(self.path,0,'')['rows']
        kinds=[[e['kind'] for e in row['events']] for row in rows]
        self.assertEqual(kinds,[['EXIT_REQUEST'],[],['UNKNOWN'],['SELL'],['BUY'],[]])
        self.assertNotIn('-0.75',json.dumps(rows[2]))  # unknown is not a realized loss

    def test_old_and_duplicate_event_not_repeated(self):
        original=self.path.read_text().splitlines()
        tick=json.loads(original[1])
        ev=tick['profiles']['20']['events'][0]
        tick['profiles']['20']['events']=[ev,ev,[ev[0]-1,'SIGNAL',MINT,0.75]]
        self.path.write_text(original[0]+'\n'+json.dumps(tick)+'\n')
        a=read_records(self.path,0,'')
        self.assertEqual(len(a['rows'][0]['events']),1)
        self.assertEqual(read_records(self.path,a['cursor'],SESSION)['rows'],[])
        self.assertEqual(read_records(self.path,0,'')['rows'][0]['sequence'],a['rows'][0]['sequence'])

    def test_http_reads_only_with_key_on_exact_host(self):
        class Server(ThreadingHTTPServer):
            def server_bind(self):
                super().server_bind()
                self.RequestHandlerClass = handler(self.test_path,TOKEN,self.server_port)
        Server.test_path=self.path
        with Server(('127.0.0.1',0),None) as server:
            runner=threading.Thread(target=server.serve_forever,daemon=True);runner.start()
            try:
                def code(headers, url='/journal/v1'):
                    with_conn=HTTPConnection('127.0.0.1',server.server_port,timeout=2)
                    try:
                        with_conn.request('GET',url,headers=headers)
                        r=with_conn.getresponse()
                        self.assertIsNone(r.getheader('Access-Control-Allow-Origin'))
                        r.read()
                        return r.status
                    finally:with_conn.close()
                auth={'Authorization':'Bearer '+TOKEN}
                self.assertEqual(code({}),403)
                self.assertEqual(code({**auth,'Origin':'https://axiom.trade'}),403)
                self.assertEqual(code({**auth,'Host':'axiom.trade'}),403)
                self.assertEqual(code(auth, '/tmp/other.json'),404)
                self.assertEqual(code({**auth, 'Origin':'moz-extension://abc-def'}),200)
            finally:server.shutdown();runner.join()


if __name__ == '__main__':unittest.main()
