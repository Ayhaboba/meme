import asyncio
import io
import json
import unittest

from record import PROGRAM
from reconcile import history, observe, reconcile

S0, S1, S2 = ("1"*64, "2"*64, "3"*64)


def tx(sig, slot, err=None):
    return dict(signature=sig, slot=slot, err=err, confirmationStatus="finalized")


def rows(*inner):
    ret = [("start", {}), ("subscribed", {}), *inner, ("stop", {"reason": "deadline"})]
    return [dict(kind=kind, version=1, session="test", source="publicnode", commitment="finalized",
                 filter_address=PROGRAM, monotonic_ns=i*10**9 if kind != "stop" else 10**10,
                 epoch_ns=100*10**9+(i*10**9 if kind != "stop" else 10**10), **fields)
            for i, (kind, fields) in enumerate(ret)]


def note(sig=S1, slot=12, digest="same", err=None, log_status="present"):
    return ("notification", dict(signature=sig, slot=slot, origin="live_ws", err=err,
                                 log_status=log_status, payload_sha256=digest))


def anchors():
    doc = dict(version=1, session="test", http_source="solana")
    doc["fences"] = [dict(session="test", filter_address=PROGRAM, commitment="finalized", slot=slot,
                           requested={"monotonic_ns": 10**9*i, "epoch_ns": 10**9*(100+i)},
                           received={"monotonic_ns":10**9*i+1, "epoch_ns":10**9*(100+i)+1}, label=label)
                       for i, (label, slot) in enumerate([("lower", 10), ("upper", 15)], 2)]
    return doc


def stub(*pages):
    pages = iter(pages)
    def call(method, params):
        if method == "getSlot":
            assert params[0]["minContextSlot"] == 15
            return 20
        assert method == "getSignaturesForAddress" and params[0] == PROGRAM
        assert params[1]["commitment"] == "finalized" and params[1]["minContextSlot"] == 15
        return next(pages)
    return call


class ReconcileTests(unittest.TestCase):
    def run_case(self, data, *pages, limit=200, cap=8, custom=None):
        return reconcile(data, custom or anchors(), "solana", stub(*pages), limit, cap)

    def test_quiet_requires_older_sentinel_and_bounded_window(self):
        r = self.run_case(rows(), [tx(S0, 10)])
        self.assertEqual(r["verdict"], "quiet_in_provider_address_index")
        self.assertTrue(r["http_address_history_complete_under_provider"])
        for page in [[], None, [tx(S0, 17)]]:
            r = self.run_case(rows(), page)
            self.assertEqual(r["verdict"], "unknown")
        a = anchors()
        a["fences"][-1]["received"]["monotonic_ns"] = 9_000_000_000
        self.assertEqual(self.run_case(rows(), [tx(S0, 10)], custom=a)["verdict"], "unknown")

    def test_http_candidate_does_not_get_live_clock_even_during_gap(self):
        for inner, expected in [((), "http_only_candidates"), ((("gap_start", {}),), "unknown")]:
            r = self.run_case(rows(*inner), [tx(S1, 12, {"reason": "failed"}), tx(S0, 9)])
            self.assertEqual(r["verdict"], expected)
            self.assertEqual(r["http_failed"], 1)
            c, = r["http_only_candidates"]
            self.assertEqual(c["origin"], "http_history")
            self.assertIsNone(c["ws_receipt_monotonic_ns"])
            self.assertFalse(c["log_event_verified"])

    def test_partial_history_retains_known_candidate_but_no_verdict(self):
        r = self.run_case(rows(), [tx(S1, 12)], limit=1, cap=1)
        self.assertFalse(r["http_address_history_complete_under_provider"])
        self.assertEqual(r["verdict"], "unknown")
        self.assertEqual(len(r["http_only_candidates"]), 1)

    def test_duplicate_matches_but_conflict_fork_truncation_or_wrong_commitment_unknown(self):
        good = self.run_case(rows(note(), note()), [tx(S1, 12), tx(S0, 10)])
        self.assertEqual(good["verdict"], "reconciled")
        self.assertEqual(good["exact_matched"], 1)
        self.assertEqual(good["ws_duplicate_rows_all_slots"], 1)
        for data in (
            rows(note(), note(digest="changed")), rows(note(), note(slot=11)),
            rows(note(log_status="truncated")), rows(note(err={"fail": True})),
        ):
            self.assertEqual(self.run_case(data, [tx(S1, 12), tx(S0, 10)])["verdict"], "unknown")
        data = rows(note())
        data[2]["commitment"] = "processed"
        data[2]["epoch_ns"] = 0
        self.assertEqual(self.run_case(data, [tx(S1, 12), tx(S0, 10)])["verdict"], "unknown")

    def test_cursor_order_and_http_faults(self):
        args = []
        pages = iter([[tx(S2, 17), tx(S1, 12)], [tx(S0, 10)]])
        def call(method, params):
            if method == "getSlot":
                return 16  # HTTP page may advance during the run, but remains above upper fence.
            args.append(params)
            return next(pages)
        result = history(call, PROGRAM, 10, 15, limit=2)
        self.assertTrue(result[1])
        self.assertEqual(args[1][1]["before"], S1)
        r = self.run_case(rows(), [tx(S1, 12)], [tx(S1, 12)], limit=1)
        self.assertEqual(r["verdict"], "unknown")
        def broken(*args):
            raise OSError("HTTP 429 fixture")
        r = reconcile(rows(), anchors(), "solana", broken)
        self.assertEqual(r["verdict"], "unknown")

    def test_controllable_anchored_websocket(self):
        from websockets.asyncio.server import serve
        from websockets.asyncio.client import connect

        async def run():
            stream = io.StringIO()
            async def handle(ws):
                self.assertEqual(json.loads(await ws.recv())["params"], [{"mentions": [PROGRAM]}, {"commitment": "finalized"}])
                await ws.send(json.dumps(dict(id=1, result=9)))
                await ws.wait_closed()
            async with serve(handle, "127.0.0.1", 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                heights = iter([10, 15])
                def call(method, params):
                    self.assertEqual(method, "getSlot")
                    return next(heights)
                doc = await observe(stream, "publicnode", PROGRAM, "solana", 3.2, 2**20, connect, call, f"ws://127.0.0.1:{port}")
            return list(map(json.loads, stream.getvalue().splitlines())), doc
        data, a = asyncio.run(run())
        self.assertEqual([x["slot"] for x in a["fences"]], [10, 15])
        self.assertEqual(self.run_case(data, [tx(S0, 9)], custom=a)["verdict"], "quiet_in_provider_address_index")


if __name__ == "__main__":
    unittest.main()
