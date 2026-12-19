"""Proof transport diagnostics remain separate from admission decisions."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from research.causal_clock.live import ProofRPCError, finalized_lookup, LiveQuotes, RunClock
from test_live_clock_integration import Clock, ManualLoop, sample, feed

SECRET = 'never-copy-this-token'
URL = 'https://example.test/' + SECRET + '/'


class ProofResponse:
    def __init__(self, value, *, response_url=URL):
        self.body = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.response_url = response_url
    def __enter__(self):
        return self
    def __exit__(self, *_):
        pass
    def geturl(self):
        return self.response_url
    def read(self, n):
        return self.body[:n]


class RpcDiagnosticTests(unittest.TestCase):
    def assert_failure(self, expected, **kwargs):
        with patch('research.causal_clock.live.urlopen', **kwargs), self.assertRaises(ProofRPCError) as err:
            finalized_lookup(URL, 'signature')
        self.assertEqual(str(err.exception), expected)
        self.assertNotIn(SECRET, str(err.exception))

    def test_request_has_same_protocol_timeout_and_version(self):
        with patch('research.causal_clock.live.urlopen', return_value=ProofResponse({'id':1,'result':None})) as opener:
            self.assertIsNone(finalized_lookup(URL, 'signature')['result'])
        request = json.loads(opener.call_args.args[0].data)
        self.assertEqual(request['method'], 'getTransaction')
        self.assertEqual(request['params'][1], {'commitment':'finalized','encoding':'jsonParsed','maxSupportedTransactionVersion':0})
        self.assertEqual(opener.call_args.kwargs['timeout'], .65)

    def test_transport_status_redacted(self):
        for exc,kind in [
            (TimeoutError(SECRET),'rpc_timeout'),
            (URLError(TimeoutError(SECRET)),'rpc_timeout'),
            (URLError(SECRET),'rpc_transport'),
            (HTTPError(URL,429,SECRET,None,None),'rpc_http_429'),
            (HTTPError(URL,503,SECRET,None,None),'rpc_http_503'),
        ]:
            with self.subTest(kind=kind):
                self.assert_failure(kind, side_effect=exc)

    def test_json_rpc_and_protocol_errors_are_distinct(self):
        for value,kind in [
            ({'id':1,'error':{'code':-32015,'message':SECRET}},'rpc_version_unsupported'),
            ({'id':1,'error':{'code':-32602,'message':SECRET}},'rpc_json_error'),
            ({'id':1,'error':SECRET},'rpc_malformed_response'),
            ({'id':2,'result':{}},'rpc_malformed_response'),
            ({'id':1},'rpc_malformed_response'),
            ({'id':1,'result':[]},'rpc_malformed_response'),
            (b'<html>','rpc_malformed_response'),
        ]:
            with self.subTest(value=value):
                self.assert_failure(kind, return_value=ProofResponse(value))
        self.assert_failure('rpc_http_redirect', return_value=ProofResponse({'id':1,'result':None}, response_url='https://other.invalid'))
        self.assert_failure('rpc_oversize_response', return_value=ProofResponse(b'x'*(4*1024**2+1)))

    def make_book(self, lookup):
        clock=Clock();loop=ManualLoop()
        q=LiveQuotes(lookup, clock=clock, wall=lambda:clock.wall)
        self.addCleanup(q.shutdown)
        def add(sec,slot=11):
            clock.wall=sec+.1
            sig,logs,_=sample(sec,slot=slot)
            received=clock.stamp()
            q.add(loop, list(feed.trades(logs,sec)), (received[1],sec,slot,sig,logs), received,clock.stamp())
            return loop.jobs[-1]
        def close(sec):
            clock.wall=sec+1.01
            return q.close_tick(sec)
        return q,add,close

    def test_late_timeout_is_logged_without_rewriting_closed_bucket(self):
        def lookup(_): raise ProofRPCError('rpc_timeout')
        q,add,close=self.make_book(lookup)
        w=add(100);w.compute()
        b,r=close(100)
        self.assertFalse(b)
        self.assertEqual(r['rejected'],{'proof_pending':1})
        previous=json.dumps(r)
        self.assertEqual(q.proof_stats()['inflight'],1)
        w.publish()
        _,later=close(101)
        self.assertEqual(json.dumps(r),previous)
        self.assertEqual(later['followups'][0]['rpc_outcome'],'rpc_timeout')
        self.assertEqual(later['followups'][0]['reason'],'unproved_after_close')
        self.assertEqual(q.proof_stats()['outcomes'],{'rpc_timeout':1})
        self.assertEqual(q.proof_stats()['timing_samples'],1)
        self.assertEqual(q.proof_stats()['proof_timing_samples'],0)
        self.assertEqual(q.candidate_rates(),{'closed_seconds':2,'mean':.5,'peak':1})

    def test_timely_status_commitment_detail_and_body_are_not_a_buy(self):
        state={'response':{'id':1,'result':None}}
        q,add,close=self.make_book(lambda _:state['response'])
        w=add(100);w.compute();w.publish()
        _,r=close(100)
        self.assertEqual(r['rejected'],{'finalized_transaction_unavailable':1})
        _,_,state['response']=sample(101,12)
        w=add(101,12);w.compute();w.publish()
        _,r=close(101)
        quote=r['quotes'][0]
        self.assertTrue(quote['eligible'])
        self.assertEqual(quote['slot'],quote['proof_slot'])
        self.assertEqual(quote['rpc_outcome'],'rpc_body')
        marks=[quote[k][1] for k in ('received','decoded','lookup_started','lookup_finished','proof_ready','published')]
        self.assertEqual(marks,sorted(set(marks)))
        self.assertEqual(q.proof_stats()['outcomes'],{'finalized_transaction_unavailable':1,'rpc_body':1})
        self.assertEqual(q.proof_stats()['proof_timing_samples'],1)

    def test_unsupported_program_instruction_has_a_local_rejection(self):
        _,_,response=sample(100,11)
        # Exact logs and successful transaction, but unknown instruction layout.
        response['result']['transaction']['message']['instructions'][0]['data']=feed.address(bytes(32))
        q,add,close=self.make_book(lambda _:response)
        w=add(100);w.compute();w.publish()
        accepted,r=close(100)
        self.assertFalse(accepted)
        self.assertEqual(r['rejected'],{'proof_unsupported_target_instruction':1})
        self.assertEqual(q.proof_stats()['outcomes'],{'rpc_body':1})

    def test_browser_breakdown_uses_text_nodes_and_never_endpoint_strings(self):
        desk=Path(__file__).with_name('web').joinpath('desk.html').read_text()
        start=desk.index('function renderRpcDetails')
        stop=desk.index('function renderCompare',start)
        renderer=desk[start:stop]
        self.assertIn('li.textContent=label+\': \'+n',renderer)
        self.assertNotIn('.slice(0,2)',renderer)
        self.assertNotIn('innerHTML',renderer)
        self.assertNotIn('proof_endpoint',renderer)
