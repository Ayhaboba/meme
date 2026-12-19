"""Read-only finalized address-level HTTP reconciliation of one WS journal."""
import argparse
import asyncio
import json
from pathlib import Path
from urllib.request import Request, urlopen

from record import ADDRESS, ENDPOINTS, PROGRAM, SIGNATURE, Tape, capture, clock

HTTP = {"solana": "https://api.mainnet-beta.solana.com", "publicnode": "https://solana-rpc.publicnode.com"}
MAX_TAPE = 128 * 2**20
DRAIN_NS = 2_000_000_000


class Invalid(ValueError):
    pass


def rpc(provider, method, params):
    b = json.dumps(dict(jsonrpc="2.0", id=1, method=method, params=params)).encode()
    req = Request(HTTP[provider], b, {"Content-Type": "application/json"})
    with urlopen(req, timeout=4) as response:
        payload = response.read(2**20 + 1)
    if len(payload) > 2**20:
        raise Invalid("oversize HTTP response")
    msg = json.loads(payload)
    if not isinstance(msg, dict) or msg.get("id") != 1 or "result" not in msg or "error" in msg:
        raise Invalid("RPC did not return a result")
    return msg["result"]


def read_rows(path):
    if Path(path).stat().st_size > MAX_TAPE:
        raise Invalid("journal exceeds recorder bound")
    with open(path, encoding="utf-8") as file:
        for i, line in enumerate(file, 1):
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("version") != 1 or row.get("seq") != i:
                raise Invalid("bad schema or non-consecutive journal sequence")
            yield row


def utc_fields():
    wall, mono = clock()
    return {"epoch_ns": wall, "monotonic_ns": mono}


async def fence(call, tape, label):
    requested = utc_fields()
    slot = await asyncio.to_thread(call, "getSlot", [{"commitment": "finalized"}])
    received = utc_fields()
    if type(slot) is not int or slot < 0:
        raise Invalid("bad getSlot result")
    return dict(label=label, slot=slot, requested=requested, received=received,
                session=tape.session, filter_address=tape.address, commitment="finalized")


async def observe(stream, source, address, provider, seconds, max_bytes, connect, call, ws_url):
    ack = asyncio.Event()

    class ObservedTape(Tape):
        def emit(self, kind, pair=None, **data):
            super().emit(kind, pair, **data)
            if kind == "subscribed":
                ack.set()

    tape = ObservedTape(stream, source, address, "finalized", max_bytes)

    async def get_fences():
        fences = []
        issue = None
        try:
            async with asyncio.timeout(seconds):
                await ack.wait()
                fences.append(await fence(call, tape, "lower"))
                await asyncio.sleep(max(1, seconds / 3))
                fences.append(await fence(call, tape, "upper"))
        except (OSError, Invalid, TimeoutError, ValueError) as err:
            issue = ("ws_ack_not_seen" if not ack.is_set()
                     else "HTTP_" + str(err.code) if hasattr(err, "code") else type(err).__name__)
        return fences, issue

    _, (fences, issue) = await asyncio.gather(capture(tape, ws_url, seconds, connect), get_fences())
    return dict(version=1, http_source=provider, session=tape.session, fences=fences, fence_error=issue)


def history(call, address, lower, upper, limit=200, pages=8, now=clock):
    """Lower fence is exclusive; require an explicit at/below-lower sentinel."""
    result = {}
    seen = set()
    prior = None
    cursor = None
    why = "page budget exhausted"
    height = None
    try:
        height = call("getSlot", [{"commitment": "finalized", "minContextSlot": upper}])
        if type(height) is not int or height < upper:
            return result, False, "finalized context has not reached upper fence", height
        for _ in range(pages):
            options = {"commitment": "finalized", "minContextSlot": upper, "limit": limit}
            if cursor is not None:
                options["before"] = cursor
            page = call("getSignaturesForAddress", [address, options])
            timestamp, monotonic = now()
            if not isinstance(page, list) or not page or len(page) > limit:
                return result, False, "no lower sentinel: empty or invalid page", height
            complete = False
            for row in page:
                sig, slot, err = row["signature"], row["slot"], row["err"]
                status = row.get("confirmationStatus")
                if (not SIGNATURE.fullmatch(sig) or type(slot) is not int or slot < 0
                        or (prior is not None and slot > prior) or sig in seen or status != "finalized"):
                    raise Invalid("out-of-order, duplicate, nonfinalized, or malformed HTTP result")
                prior = slot
                seen.add(sig)
                if slot <= lower:
                    complete = True
                elif slot <= upper:
                    bt = row.get("blockTime")
                    result[sig, slot] = dict(signature=sig, slot=slot, err=err,
                                             block_time=bt if type(bt) is int else None,
                                             discovery_epoch_ns=timestamp, discovery_monotonic_ns=monotonic,
                                             origin="http_history", ws_receipt_epoch_ns=None,
                                             ws_receipt_monotonic_ns=None, log_event_verified=False)
                cursor = sig
            if complete:
                return result, True, None, height
            if len(page) < limit:
                why = "short page without lower sentinel"
                break
    except (OSError, ValueError, TypeError, KeyError) as err:
        why = f"HTTP history incomplete: {type(err).__name__}"
    return result, False, why, height


def reconcile(rows, anchors, provider, call, limit=200, pages=8):
    reasons = []
    observed = {}
    forks = {}
    duplicates = 0
    start = end = ack = last = walls = None
    session = address = source = None
    for i, row in enumerate(rows, 1):
        m, w = row["monotonic_ns"], row["epoch_ns"]
        kind = row["kind"]
        if i == 1:
            start = m
            session, address, source = (row[k] for k in ("session", "filter_address", "source"))
            if kind != "start":
                reasons.append("missing start record")
        if (row["session"], row["filter_address"], row["source"], row["commitment"]) != (session, address, source, "finalized"):
            reasons.append("scope, provider, session or commitment mismatch")
        if last is not None and (m < last or w < walls):
            reasons.append("journal clock reversed")
        last, walls = m, w
        if end is not None:
            reasons.append("record after stop")
        if kind == "subscribed":
            if ack is not None:
                reasons.append("multiple subscription sessions")
            ack = m
        if kind == "stop":
            end = m
            if row.get("gap_open") or row.get("reason") != "deadline":
                reasons.append("capture ended early or with open gap")
        if kind in {"disconnect", "gap_start", "gap_end", "malformed", "handshake_rejected"}:
            reasons.append("journal gap or unhealthy stream")
        if kind != "notification":
            continue
        sig, slot = row["signature"], row["slot"]
        if not SIGNATURE.fullmatch(sig) or type(slot) is not int or slot < 0:
            raise Invalid("invalid notification key")
        if ack is None or row.get("origin") != "live_ws":
            reasons.append("notification without matching live subscription")
        k = sig, slot
        prev = observed.get(k)
        if prev is not None:
            duplicates += 1
            if prev.get("payload_sha256") != row.get("payload_sha256"):
                reasons.append("WS payload conflict")
        if sig in forks and forks[sig] != slot:
            reasons.append("signature appears at different WS slots")
        forks[sig] = slot
        observed.setdefault(k, row)
    if ack is None or end is None:
        reasons.append("incomplete WS session")
    if anchors.get("fence_error"):
        reasons.append("fence acquisition failed: " + str(anchors["fence_error"]))
    if anchors.get("http_source") != provider or provider == source:
        reasons.append("HTTP provider is not the independent fence provider")
    if anchors.get("version") != 1 or anchors.get("session") != session or not ADDRESS.fullmatch(address or ""):
        reasons.append("anchor or address identity mismatch")
    try:
        lo, hi = anchors["fences"]
        if (lo["label"], hi["label"]) != ("lower", "upper") or any(
            x["session"] != session or x["filter_address"] != address or x["commitment"] != "finalized"
            for x in (lo, hi)
        ):
            raise Invalid
        lower, upper = lo["slot"], hi["slot"]
        if type(lower) is not int or type(upper) is not int or not 0 <= lower < upper or upper-lower > 10000:
            raise Invalid
        clocks = [x[k] for x in (lo, hi) for k in ("requested", "received")]
        mono = [c["monotonic_ns"] for c in clocks]
        epoch = [c["epoch_ns"] for c in clocks]
        if (mono != sorted(mono) or epoch != sorted(epoch) or start is None or ack is None or end is None
                or not start <= ack <= mono[0] or end - mono[-1] < DRAIN_NS):
            reasons.append("finalized fences not within a healthy drained WS window")
    except (KeyError, TypeError, ValueError):
        return dict(verdict="unknown", reasons=sorted(set(reasons+["invalid or absent slot fences"])),
                    http_address_history_complete_under_provider=False, http_only_candidates=[])
    if anchors.get("session") != session or any(
        x["session"] != session or x["filter_address"] != address or x["commitment"] != "finalized" for x in (lo, hi)
    ) or not ADDRESS.fullmatch(address or ""):
        return dict(verdict="unknown", reasons=sorted(set(reasons+["unsafe scope for HTTP comparison"])),
                    http_address_history_complete_under_provider=False, http_only_candidates=[])
    hist, complete, why, height = history(call, address, lower, upper, limit, pages)
    if not complete:
        reasons.append(why)
    ws = {k: v for k, v in observed.items() if lower < k[1] <= upper}
    ws_only, http_only = ws.keys()-hist.keys(), hist.keys()-ws.keys()
    if ws_only:
        reasons.append("WS-only address keys; possible provider, scope or fork discrepancy")
    shared = ws.keys() & hist.keys()
    if any(ws[k]["err"] != hist[k]["err"] for k in shared):
        reasons.append("WS and HTTP transaction errors disagree")
    ws_incomplete = sum(v.get("log_status") != "present" for v in ws.values())
    if ws_incomplete:
        reasons.append("WS log payload missing or truncated")
    status = "unknown" if reasons else "http_only_candidates" if http_only else "reconciled" if hist else "quiet_in_provider_address_index"
    return dict(verdict=status, reasons=sorted(set(reasons)), lower_slot_exclusive=lower,
                upper_slot_inclusive=upper, http_context_slot=height,
                http_address_history_complete_under_provider=complete, ws_address=address,
                ws_source=source, http_source=provider, commitment="finalized",
                ws_unique=len(ws), ws_duplicate_rows_all_slots=duplicates,
                ws_payload_incomplete=ws_incomplete, http_unique=len(hist),
                http_failed=sum(x["err"] is not None for x in hist.values()),
                ws_failed=sum(x["err"] is not None for x in ws.values()),
                exact_matched=len(shared), ws_only_count=len(ws_only),
                http_only_candidates=[hist[k] for k in sorted(http_only, key=lambda x:(x[1],x[0]))],
                proof_scope="finalized address references, not swaps or proof of packet loss")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("observe", "reconcile"):
        p = sub.add_parser(name)
        p.add_argument("--tape", required=True)
        p.add_argument("--anchors", required=True)
        p.add_argument("--http", choices=HTTP, default="solana")
        if name == "observe":
            p.add_argument("--ws", choices=ENDPOINTS, default="publicnode")
            p.add_argument("--address", default=PROGRAM)
            p.add_argument("--seconds", type=int, default=14)
            p.add_argument("--max-mib", type=int, default=32)
        else:
            p.add_argument("--pages", type=int, default=8)
            p.add_argument("--page-size", type=int, default=200)
    a = parser.parse_args()
    call = lambda method, params: rpc(a.http, method, params)
    if a.command == "observe":
        if (a.ws == a.http or not 8 <= a.seconds <= 60 or not 1 <= a.max_mib <= 128
                or not ADDRESS.fullmatch(a.address)):
            parser.error("require different providers, valid Base58 address, 8..60s and 1..128 MiB")
        from websockets.asyncio.client import connect
        with open(a.anchors, "x", encoding="utf-8") as anchors, open(a.tape, "x", encoding="utf-8") as stream:
            doc = asyncio.run(observe(stream, a.ws, a.address, a.http, a.seconds,
                                      a.max_mib*2**20, connect, call, ENDPOINTS[a.ws]))
            json.dump(doc, anchors, indent=2)
    else:
        if not 1 <= a.pages <= 16 or not 1 <= a.page_size <= 500:
            parser.error("page count outside 1..16 or page size outside 1..500")
        try:
            with open(a.anchors, encoding="utf-8") as file:
                doc = json.loads(file.read(16384))
            result = reconcile(read_rows(a.tape), doc, a.http, call, a.page_size, a.pages)
        except (OSError, TypeError, AttributeError, ValueError, KeyError):
            result = dict(verdict="unknown", reasons=["unreadable or invalid journal/fences"])
        print(json.dumps(result, indent=2))
        return 2 if result["verdict"] == "unknown" else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
