import asyncio
from contextlib import redirect_stdout
import io
import json
import struct
import unittest
from unittest.mock import patch

import latency_fee_probe as f
import pumpswap as s
from test_pumpswap import P, TARGET, frame, payload


def raw(side):
    r = bytearray(payload(side, 10))
    quote, lp, protocol, creator = 1_000_000, 200, 9300, 3000
    qsign = 1 if side == s.BUY else -1
    struct.pack_into('<7Q', r, 64, quote, 2, lp, 93, protocol,
                     quote + qsign * lp, quote + qsign * (lp + protocol + creator))
    struct.pack_into('<2Q', r, 344, 30, creator)
    return bytes(r)


def tx(logs, *, failed=False, version='legacy', fee=20_000, instructions=(), **message):
    return {'version': version, 'blockTime': 10, 'slot': 324, 'meta': {
        'err': {'failed': True} if failed else None, 'fee': fee,
        'logMessages': logs, 'innerInstructions': [],
    }, 'transaction': {'signatures': ['a'], 'message': {'instructions': list(instructions), **message}}}


def budget(raw):
    return {'programId': f.COMPUTE, 'data': s.address(raw)}


class ProbeTests(unittest.TestCase):
    def test_fee_fields_both_directions_and_bad_amount(self):
        for side in (s.BUY, s.SELL):
            r = raw(side)
            d = f.fee_components(r)
            self.assertEqual((d['lp'], d['protocol'], d['creator_field']), (200, 9300, 3000))
            self.assertEqual((d['gross_bps'], d['residual']), (125., 0))
            self.assertIsNone(f.fee_components(r[:344])['creator_field'])
            corrupt = r[:104] + struct.pack('<Q', 5) + r[112:]
            self.assertIsNone(f.fee_components(corrupt))

    def test_exact_quote_input_variant_has_inverted_fields(self):
        r = bytearray(raw(s.BUY))
        # Independently replayed exact-quote variant; use synthetic amounts with same identities.
        struct.pack_into('<7Q', r, 64, 1_012_500, 2, 200, 93, 9300, 1_000_200, 1_000_000)
        for ix in (b'buy_exact_quote_in', b'buy_exact_quote_in_v2'):
            struct.pack_into('<I', r, 401, len(ix))
            r[405:405+len(ix)] = ix
            d = f.fee_components(bytes(r))
            self.assertEqual((d['quote'], d['gross'], d['gross_bps']), (1_000_000, 12_500, 125))
        r[405] = ord('!')
        self.assertIsNone(f.fee_components(bytes(r)))

    def test_priority_uses_requested_cu_or_v1_and_reconciles(self):
        limit, price = budget(struct.pack('<BI', 2, 1_500_000)), budget(struct.pack('<BQ', 3, 10_000))
        t = tx([], version=0, instructions=[limit, price], fee=19_000)
        t['meta']['computeUnitsConsumed'] = 1
        self.assertEqual(f.priority(t, 19_000), 14_000)  # requested limit clamped, not CU used
        self.assertIsNone(f.priority(t, 24_000))  # unexplained base split
        self.assertIsNone(f.priority(tx([], instructions=[price]), 19_000))
        self.assertEqual(f.priority(tx([], version=1, transactionConfig={'priorityFee': 975}), 5975), 975)
        self.assertIsNone(f.priority(tx([], version=1), 5000))
        self.assertEqual(f.priority(tx([]), 5000), 0)

    def test_history_cli_separates_failed_swaps_transfers_and_network(self):
        tip = {'programId': f.SYSTEM, 'parsed': {'type': 'transfer', 'info': {
            'destination': sorted(f.JITO)[0], 'lamports': 900,
        }}}
        funding = {'programId': f.SYSTEM, 'parsed': {'type': 'createAccount', 'info': {'lamports': 4000}}}
        x = tx(frame(raw(s.BUY)) + frame(raw(s.SELL)), fee=5000, instructions=[tip])
        x['meta']['innerInstructions'] = [{'instructions': [funding]}]
        fail = tx(frame(raw(s.BUY)), failed=True, fee=17000)
        index = [dict(signature=c, slot=324) for c in ('ok', 'failed', 'missing')]

        def mock_rpc(url, method, params):
            if method == 'getSignaturesForAddress':
                self.assertEqual(params[0], P)
                return index
            self.assertEqual(method, 'getTransaction')
            self.assertEqual(params[1]['maxSupportedTransactionVersion'], 1)
            return {'ok': x, 'failed': fail}.get(params[0])

        with patch.object(f, 'lookup', return_value=(True, 6)), patch.object(f, 'rpc', side_effect=mock_rpc):
            with redirect_stdout(io.StringIO()) as out:
                self.assertEqual(f.main(['--mint', TARGET, '--pool', P, '--history', '3', '--sol-usd', '100']), 0)
        data = json.loads(out.getvalue())
        h = data['history']
        self.assertEqual(h['counts'], dict(listed=3, verified_transactions=1, verified_swap_events=2,
                                          failed_pool_referencing=1, rpc_null=1))
        n = h['network_and_separate_transfers_lamports']
        self.assertEqual((n['network']['n'], n['network']['p50'], n['priority']['p50']), (1, 5000, 0))
        self.assertEqual((n['jito_transfer']['p50'], n['account_funding']['p50']), (900, 4000))
        self.assertEqual(h['failed_pool_referencing_network_lamports']['p50'], 17000)
        self.assertAlmostEqual(data['illustrative_fee_only_round_trip']['fees_only_total_usd'], .051)
        self.assertIsNone(f.other_movements(dict(x, meta=dict(x['meta'], innerInstructions=None)))[0])

    def test_exact_signature_only_matches_successful_transaction_and_pool(self):
        val = tx(frame(raw(s.SELL)), fee=5000)
        with patch.object(f, 'rpc', return_value=val) as fetch:
            d = f.one_transaction('http://unused', P, 'a')
            self.assertTrue(d['verified_pool_swap'])
            self.assertEqual(d['venue_fees_per_event_lamports_and_bps'][0]['gross_bps'], 125)
            self.assertEqual(d['network_fee_lamports'], 5000)
            self.assertFalse(f.one_transaction('http://unused', 'other', 'a')['verified_pool_swap'])
            with self.assertRaises(f.RPCError):
                f.one_transaction('http://unused', P, 'b')
            self.assertEqual(fetch.call_args.args[2][1]['maxSupportedTransactionVersion'], 1)

    def test_paired_feed_counts_not_pool_activity_or_submission_latency(self):
        rec = {('a', 1): {'processed': (2., 200.1), 'confirmed': (1.9, 200.0)},
               ('a', 2): {'confirmed': (3., 201.1)},  # different slot cannot pair
               ('b', 1): {'confirmed': (3.5, 202.0)}}
        l = f.live_summary(rec, {1: 199, 2: None})
        self.assertEqual(l['matched_confirmed_minus_processed_s']['n'], 1)
        self.assertAlmostEqual(l['matched_confirmed_minus_processed_s']['p50'], -.1)
        self.assertEqual(l['confirmed_trade_notification_intervals_s']['n'], 2)
        self.assertEqual(l['estimate_local_wall_clock_minus_block_time_s']['confirmed']['n'], 2)

    def test_only_rpc_read_methods_permitted(self):
        with patch.object(f, 'urlopen', side_effect=AssertionError('network must not be used')):
            with self.assertRaises(ValueError):
                f.rpc('https://unused.invalid', 'sendTransaction', [])


class LiveProbeTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_ws_collects_verified_pair_and_counts_failures(self):
        from websockets.asyncio.server import serve

        def note(level, sig, err=None, data=None):
            value = {'signature': sig, 'err': err, 'logs': frame(data if data is not None else raw(s.SELL))}
            return dict(method='logsNotification', params=dict(subscription=level, result={
                'context': {'slot': 324}, 'value': value}))

        async def handler(ws):
            for level in f.LEVELS:
                request = json.loads(await ws.recv())
                self.assertEqual(request['params'], [{'mentions': [P]}, {'commitment': level}])
                await ws.send(json.dumps(dict(id=request['id'], result=request['id'] + 10)))
            for d in [note(10, 's'), note(10, 's'), note(11, 's'),
                      note(10, 'x', err={'bad': True}), note(10, 'n', data=payload(s.BUY, 10, pool=bytes(32))), {}]:
                await ws.send(json.dumps(d))
            await ws.wait_closed()

        def mock_rpc(url, method, args):
            self.assertEqual((method, args), ('getBlockTime', [324]))
            return 10

        with patch.object(f, 'rpc', side_effect=mock_rpc):
            async with serve(handler, '127.0.0.1', 0) as server:
                result = await asyncio.wait_for(f.live(
                    'ws://127.0.0.1:' + str(server.sockets[0].getsockname()[1]), 'http://unused', P, .25), 3)
        counts = result['counts']
        self.assertEqual(counts['processed_duplicate'], 1)
        self.assertEqual(counts['processed_failed'], 1)
        self.assertEqual(counts['processed_no_verified_swap_event'], 1)
        self.assertEqual(counts['ws_malformed_message'], 1)
        self.assertEqual(result['matched_confirmed_minus_processed_s']['n'], 1)
