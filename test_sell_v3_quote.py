"""SellV3 fixtures are synthetic and never send a transaction."""
import base64
import struct
import unittest

import feed
from research.causal_clock.live import LiveQuotes
from research.feedback_train.bridge import verify_quote
from research.sol_provenance.prove_quote import PUMP, WSOL, USDC, ZERO, b58
from test_live_clock_integration import Clock, ManualLoop, MINT, sample

TOKEN = 'TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA'
SELLER = feed.address(bytes(range(1,33)))
CURVE = feed.address(bytes(range(2,34)))
SELL_V3 = bytes.fromhex('1c92de7726c469d5')
BUY_V3 = bytes.fromhex('07051dc4f5176550')


def sell_response(*, version=1, denomination=WSOL, data=SELL_V3, seller=SELLER,
                  event_denomination=ZERO, event_native=True, warm_logs=None, wall=100):
    signature, _, rpc = sample(wall)
    code = feed.TAG+struct.pack('<32sQQ?32sqQQ',b58(MINT),100_000,20_000_000,False,
                                b58(SELLER),wall,30_000_000_000,180_000_000_000)
    if event_native:
        name = b'sell'
        code = code.ljust(258, b'\0') + struct.pack('<I', len(name)) + name + bytes(33)
        code += struct.pack('<I', 0) + b58(event_denomination)
    logs = [f'Program {PUMP} invoke [1]', 'Program data: '+base64.b64encode(code).decode(),
            f'Program {PUMP} success']
    if warm_logs:
        logs = warm_logs
    tx = rpc['result']
    tx.update(version=version)
    tx['meta']['logMessages'] = logs
    message = tx['transaction']['message']
    accounts = [feed.address(bytes([i+5])*32) for i in range(17)]
    accounts[1],accounts[2],accounts[4],accounts[5],accounts[8] = MINT,denomination,TOKEN,CURVE,seller
    accounts[14],accounts[16] = ZERO,PUMP
    message.update(instructions=[dict(programId=PUMP,accounts=accounts,
                                      data=feed.address(data+struct.pack('<QQ',20_000_000,50_000)))],
                   accountKeys=[dict(pubkey=k,source='transaction') for k in accounts])
    return (100,wall,11,signature,logs),rpc


class SellV3QuoteTests(unittest.TestCase):
    def assert_rejected(self, **kw):
        packet,rpc = sell_response(**kw)
        self.assertIsNone(verify_quote(MINT,packet,rpc))

    def test_explicit_native_seller_and_reserves(self):
        for version in ('legacy',0,1):
            packet,rpc = sell_response(version=version)
            q = verify_quote(MINT,packet,rpc)
            self.assertEqual((q['asset'],q['slot'],q['signature']),('SOL',11,packet[3]))
            self.assertEqual((q['outer_instruction'],q['inner_instruction']),(0,None))
            self.assertEqual((q['reserve_sol'],q['reserve_token']),(30.,180000.))

    def test_unsupported_version_buy_curve_and_native_mismatches(self):
        for kw in [dict(version=2),dict(version=True),dict(version=None), dict(version="1"),
                   dict(data=BUY_V3),dict(denomination=USDC),dict(event_denomination=USDC),
                   dict(event_native=False),dict(seller=CURVE)]:
            with self.subTest(kw=kw): self.assert_rejected(**kw)

    def test_v1_does_not_expand_other_layouts(self):
        signature,logs,rpc = sample(100)
        packet = (100,100,11,signature,logs)
        for version in (2,1,0):
            rpc['result']['version'] = version
            self.assertEqual(bool(verify_quote(MINT,packet,rpc)),version==0)

    def test_v1_requires_resolved_transaction_accounts(self):
        for case in ('unresolved','ALT','missing'):
            packet,rpc = sell_response()
            message = rpc['result']['transaction']['message']
            if case == 'unresolved': message['instructions'][0]['accounts'][8] = 8
            if case == 'ALT': message['accountKeys'][8]['source'] = 'lookupTable'
            if case == 'missing': message['accountKeys'].pop(8)
            self.assertIsNone(verify_quote(MINT,packet,rpc))

    def test_fail_closed_on_mismatch_and_gate_causal_order(self):
        packet,rpc = sell_response()
        self.assertIsNone(verify_quote(MINT,(*packet[:2],12,*packet[3:]),rpc))
        self.assertIsNone(verify_quote(MINT,(*packet[:4],packet[4]+['Log truncated']),rpc))
        for now in (100.3,101.001):
            clock, loop = Clock(),ManualLoop()
            gate = LiveQuotes(lambda sig: rpc,clock=clock,wall=lambda:clock.wall)
            try:
                received=clock.stamp()
                gate.add(loop,list(feed.trades(packet[4],100)),
                         (received[1],*packet[1:]),received,clock.stamp())
                clock.wall=now; loop.jobs[0].compute();loop.jobs[0].publish()
                clock.wall=101.012; buckets,report=gate.close_tick(100)
                self.assertEqual(report['admitted'], int(now < 101))
                self.assertEqual(bool(buckets), now < 101)
                if now >= 101: self.assertEqual(report['rejected'],{'outside_observation_second':1})
            finally:
                gate.shutdown()
