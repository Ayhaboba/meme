"""Append-only observation tape. Only opens a public logsSubscribe connection."""
import argparse
import asyncio
from collections import OrderedDict
import hashlib
import json
import re
import time
import uuid

PROGRAM = "6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P"
ENDPOINTS = {"solana": "wss://api.mainnet-beta.solana.com", "publicnode": "wss://solana-rpc.publicnode.com"}
B58 = r"[1-9A-HJ-NP-Za-km-z]"
SIGNATURE = re.compile(B58 + "{64,88}")
ADDRESS = re.compile(B58 + "{32,44}")


class OutputLimit(Exception):
    """Stop before writing a partial or oversized record."""


def clock():
    return time.time_ns(), time.monotonic_ns()


class Tape:
    def __init__(self, stream, source, address, commitment, max_bytes=32 * 2**20):
        self.stream, self.source, self.address, self.commitment = stream, source, address, commitment
        self.session = uuid.uuid4().hex
        self.seq = self.connection = 0
        self.seen = OrderedDict()
        self.max_bytes = max_bytes
        self.byte_count = 0

    def emit(self, kind, pair=None, **data):
        wall, mono = pair if pair is not None else clock()
        line = json.dumps(dict(
            version=1, session=self.session, seq=self.seq + 1, connection=self.connection,
            kind=kind, source=self.source, commitment=self.commitment,
            filter_address=self.address, epoch_ns=wall, monotonic_ns=mono, **data
        ), separators=(",", ":"), allow_nan=False) + "\n"
        # JSON ensure_ascii defaults to True, so character and UTF-8 byte lengths agree.
        # Reserve enough for the final bounded status even when a frame is rejected.
        if self.byte_count + len(line) > self.max_bytes - (0 if kind == "stop" else 1024):
            raise OutputLimit
        self.stream.write(line)
        self.stream.flush()
        self.byte_count += len(line)
        self.seq += 1

    def notification(self, msg, pair, subscription):
        try:
            if msg["method"] != "logsNotification" or msg["params"]["subscription"] != subscription:
                raise ValueError
            result = msg["params"]["result"]
            slot = result["context"]["slot"]
            value = result["value"]
            signature, logs, err = value["signature"], value["logs"], value["err"]
            if type(slot) is not int or slot < 0 or not SIGNATURE.fullmatch(signature):
                raise ValueError
            if logs is not None and (not isinstance(logs, list) or not all(isinstance(s, str) for s in logs)):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.emit("malformed", pair, phase="notification")
            return
        payload = json.dumps([logs, err], sort_keys=True, separators=(",", ":")).encode()
        digest = hashlib.sha256(payload).hexdigest()
        key = (signature, slot)
        prior = self.seen.get(key)
        self.seen[key] = digest
        self.seen.move_to_end(key)
        if len(self.seen) > 32768:
            self.seen.popitem(last=False)
        self.emit("notification", pair, subscription=subscription, slot=slot,
                  signature=signature, logs=logs, err=err, payload_sha256=digest,
                  occurrence="first" if prior is None else "duplicate" if prior == digest else "conflict",
                  log_status="absent" if logs is None else "truncated" if "Log truncated" in logs else "present",
                  quote_status="unverified", block_time=None, origin="live_ws")


async def capture(tape, url, seconds, connect):
    request = dict(jsonrpc="2.0", id=1, method="logsSubscribe",
                   params=[{"mentions": [tape.address]}, {"commitment": tape.commitment}])
    deadline = asyncio.get_running_loop().time() + seconds
    gap_open = False
    last = None
    outcome = "deadline"
    tape.emit("start")
    try:
        async with asyncio.timeout_at(deadline):
            while True:
                tape.connection += 1
                tape.emit("connecting")
                try:
                    async with connect(url, open_timeout=5, close_timeout=1, max_size=2**20,
                                       max_queue=16) as ws:
                        await ws.send(json.dumps(request))
                        frame = await asyncio.wait_for(ws.recv(), timeout=6)
                        pair = clock()  # before parsing, decoding, or appending
                        msg = json.loads(frame)
                        if not isinstance(msg, dict) or msg.get("id") != 1 or type(msg.get("result")) is not int:
                            tape.emit("handshake_rejected", pair)
                            raise ValueError("unrecognized subscription response")
                        sub = msg["result"]
                        tape.emit("subscribed", pair, subscription=sub)
                        if gap_open:
                            tape.emit("gap_end", pair, subscription=sub, recovered=False)
                            gap_open = False
                        async for frame in ws:
                            pair = clock()
                            try:
                                msg = json.loads(frame)
                            except (UnicodeError, ValueError):
                                tape.emit("malformed", pair, phase="decode")
                                continue
                            tape.notification(msg, pair, sub)
                            last = pair[1]
                    raise ConnectionError("stream closed")
                except (OSError, ValueError, TimeoutError, WS_EXCEPTION) as exc:
                    tape.emit("disconnect", error_type=type(exc).__name__)
                    if not gap_open:
                        tape.emit("gap_start", last_frame_monotonic_ns=last)
                        gap_open = True
                    await asyncio.sleep(0.5)
    except TimeoutError:
        pass
    except OutputLimit:
        outcome = "byte_limit"
    except asyncio.CancelledError:
        outcome = "interrupted"
        raise
    finally:
        tape.emit("stop", reason=outcome, gap_open=gap_open)


# Keep the fixture importable without websockets.
try:
    from websockets.exceptions import WebSocketException as WS_EXCEPTION
except ImportError:
    class WS_EXCEPTION(Exception):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="new JSONL path; refuses to overwrite")
    parser.add_argument("--address", default=PROGRAM, help="mint or program pubkey")
    parser.add_argument("--rpc", choices=ENDPOINTS, default="solana")
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--max-mib", type=int, default=32, help="hard output bound, 1..128 MiB")
    parser.add_argument("--commitment", choices=["processed", "confirmed", "finalized"], default="confirmed")
    args = parser.parse_args()
    if not ADDRESS.fullmatch(args.address) or not 1 <= args.seconds <= 3600:
        parser.error("invalid Base58 address or seconds outside 1..3600")
    if not 1 <= args.max_mib <= 128:
        parser.error("--max-mib outside 1..128")
    from websockets.asyncio.client import connect
    with open(args.out, "x", encoding="utf-8") as stream:
        tape = Tape(stream, args.rpc, args.address, args.commitment, args.max_mib * 2**20)
        try:
            asyncio.run(capture(tape, ENDPOINTS[args.rpc], args.seconds, connect))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
