import asyncio
import io
import json
import unittest

from record import PROGRAM, Tape, capture


def msg(subscription, slot, logs, signature="1" * 64):
    return {"method": "logsNotification", "params": {"subscription": subscription, "result": {
        "context": {"slot": slot}, "value": {"signature": signature, "logs": logs, "err": None}}}}


class Fixture(unittest.TestCase):
    def test_roundtrip_duplicates_conflicts_and_clock_order(self):
        stream = io.StringIO()
        tape = Tape(stream, "fixture", PROGRAM, "confirmed")
        tape.notification(msg(7, 45, ["a"]), (100, 1), 7)
        tape.notification(msg(7, 45, ["a"]), (98, 2), 7)
        tape.notification(msg(7, 45, ["b"]), (99, 3), 7)
        tape.notification(msg(7, 44, ["Log truncated"]), (99, 4), 7)
        tape.notification(msg(8, 41, None), (100, 5), 7)
        a = list(map(json.loads, stream.getvalue().splitlines()))
        self.assertEqual([x.get("occurrence") for x in a], ["first", "duplicate", "conflict", "first", None])
        self.assertEqual([x["monotonic_ns"] for x in a], [1, 2, 3, 4, 5])
        self.assertEqual(a[1]["epoch_ns"], 98)
        self.assertEqual(a[3]["slot"], 44)
        self.assertEqual(a[3]["log_status"], "truncated")
        self.assertIsNone(a[0]["block_time"])
        self.assertEqual(a[0]["quote_status"], "unverified")
        self.assertEqual(a[-1]["kind"], "malformed")

    def test_controlled_socket_disconnect_reconnect_and_repeat(self):
        from websockets.asyncio.client import connect
        from websockets.asyncio.server import serve

        async def run(max_bytes=32 * 2**20):
            stream = io.StringIO()
            calls = 0

            async def handle(ws):
                nonlocal calls
                request = json.loads(await ws.recv())
                self.assertEqual(request["method"], "logsSubscribe")
                self.assertEqual(request["params"], [{"mentions": [PROGRAM]}, {"commitment": "confirmed"}])
                calls += 1
                sub = calls
                await ws.send(json.dumps({"id": 1, "result": sub}))
                await ws.send(json.dumps(msg(sub, 14, ["data" if max_bytes > 4096 else "x" * 8192])))
                if sub == 1:
                    await ws.close()
                else:
                    await ws.wait_closed()

            async with serve(handle, "127.0.0.1", 0) as server:
                port = server.sockets[0].getsockname()[1]
                await capture(Tape(stream, "fixture", PROGRAM, "confirmed", max_bytes),
                              f"ws://127.0.0.1:{port}", 1.0, connect)
            return list(map(json.loads, stream.getvalue().splitlines()))

        a = asyncio.run(run())
        self.assertEqual([x["kind"] for x in a], ["start", "connecting", "subscribed", "notification",
                         "disconnect", "gap_start", "connecting", "subscribed", "gap_end", "notification", "stop"])
        self.assertEqual(a[-2]["occurrence"], "duplicate")
        self.assertFalse(a[-3]["recovered"])
        self.assertEqual([x["seq"] for x in a], list(range(1, len(a) + 1)))
        b = asyncio.run(run(4096))
        self.assertEqual([x["kind"] for x in b], ["start", "connecting", "subscribed", "stop"])
        self.assertEqual(b[-1]["reason"], "byte_limit")
        self.assertEqual(b[-1]["seq"], 4)


if __name__ == "__main__":
    unittest.main()
