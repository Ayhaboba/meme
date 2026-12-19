"""Paired, offline H01 labels. Missing is distinct from an observed rejection."""

import base64
import itertools
from struct import error as StructError
from struct import unpack_from

from research.causal_clock.live import complete_trace

from .curve import NETWORK, C, P, decode, enter, fees, liquidate, require
from .evidence import NS, admission, fresh, shortlist
from .observe import PLAN, PUMP, SWAPS, V3, WSOL, b58, instructions

INVALID = (ValueError, KeyError, TypeError, IndexError, StructError)


def header(ev, slot):
    b = ev["headers"].get(str(slot), {}).get("result")
    require(
        b and b["parentSlot"] < slot and b["blockhash"] and type(b["blockTime"]) is int,
        "unverified_header",
    )
    return b


def receipt(tx, row, mint, curve):
    require(
        tx
        and tx["meta"]["err"] is None
        and tx["slot"] == row["slot"]
        and tx["blockTime"] == row["blockTime"]
        and tx["transaction"]["signatures"][0] == row["signature"],
        "missing_receipt",
    )
    logs = tx["meta"]["logMessages"]
    require(
        logs and complete_trace(logs) and tx["meta"]["innerInstructions"] is not None,
        "incomplete_trace",
    )
    pump = [(path, ix) for path, ix in instructions(tx) if ix["programId"] == PUMP]
    require(
        sum(line == "Program " + PUMP + " success" for line in logs) == len(pump),
        "incomplete_pump_log",
    )
    matches = []
    for path, ix in pump:
        a = ix["accounts"]
        if mint not in a:
            continue
        tag = b58(ix["data"])[:8].hex()
        name, side, mi, qi, ci = (SWAPS | V3)[tag]
        require(
            a[mi] == mint and a[ci] == curve and (qi is None or a[qi] == WSOL),
            "not_sol_swap",
        )
        matches.append((path, name, side))
    require(len(matches) == 1, "ambiguous_instruction")
    path, name, side = matches[0]
    stack, events = [], []
    for line in logs:
        parts = line.split()
        if line.startswith("Program ") and len(parts) >= 3:
            if parts[2] == "invoke":
                stack.append(parts[1])
            elif parts[2] == "success":
                stack.pop()
        if line.startswith("Program data: ") and stack and stack[-1] == PUMP:
            data = base64.b64decode(line[14:], validate=True)
            if data[:8].hex() == "bddb7fd34ee661ee" and data[8:40] == b58(mint):
                events.append(data)
    require(len(events) == 1, "ambiguous_event")
    event = events[0]
    amount, tokens, buy = unpack_from("<QQB", event, 40)
    require(buy == int(side == "buy") and amount and tokens, "trade_identity")
    x, y, rx, ry = unpack_from("<QQQQ", event, 97)
    require(x and y, "missing_native_reserves")
    return {
        "a_path": str(path),
        "a_ix": name,
        "a_x": x,
        "a_y": y,
        "a_rx": rx,
        "a_ry": ry,
        "a_protocol": unpack_from("<Q", event, 161)[0],
        "a_creator": unpack_from("<Q", event, 209)[0],
        "a_protocol_fee": unpack_from("<Q", event, 169)[0],
        "a_creator_fee": unpack_from("<Q", event, 217)[0],
        "a_caller": tx["transaction"]["message"]["instructions"][path[0]]["programId"],
        "a_amount": amount,
        "a_tokens": tokens,
        "a_side": side,
    }


def archive(d, h, start, ev):
    out = {"a": "?", "a_net": None}
    try:
        require(
            header(ev, ev["watermark"])["blockTime"] >= start + h + PLAN["window_s"],
            "incomplete_horizon",
        )
        hist = ev["history"][d["curve"]]["result"]
        require(
            hist
            and any(
                r["signature"] == d["signature"] and r["slot"] == d["slot"]
                for r in hist
            ),
            "history_without_anchor",
        )
        require(
            all(a["slot"] >= b["slot"] for a, b in itertools.pairwise(hist))
            and len({r["signature"] for r in hist}) == len(hist),
            "history_order",
        )
        rows = [r for r in hist if d["entry_slot"] < r["slot"] <= ev["watermark"]]
        require(
            all(
                type(r["blockTime"]) is int and r["confirmationStatus"] == "finalized"
                for r in rows
            ),
            "history_clock",
        )
        candidates = shortlist(rows, start, h)
        if not candidates:
            return dict(out, a="0", a_reason="no_successful_reference")
        require(len(candidates) == 1, "same_slot_ambiguity")
        r = candidates[0]
        out.update(a_signature=r["signature"], a_slot=r["slot"], a_time=r["blockTime"])
        tx = ev["receipts"][r["signature"]]["result"]
        out.update(receipt(tx, r, d["mint"], d["curve"]))
        out.update(a="1", a_reason="post_swap_proxy")
        require((out["a_protocol"], out["a_creator"]) == (P, C), "swap_fee_change")
        gross = d["qty"] * out["a_x"] // (out["a_y"] + d["qty"])
        out["a_net"] = gross - fees(gross) - NETWORK - d["debit"]
    except INVALID as exc:
        out["a_reason"] = str(exc)[:96]
    return out


def stamps(s, prefix):
    return {
        prefix + k: s[k]
        for k in ("sent", "received", "decoded", "published", "slot", "number")
    }


def probe(meta, samples, entry, start, h, ev):
    lo = entry["published"] + h * NS
    high = lo + PLAN["window_s"] * NS
    latest = entry["slot"]
    for s in samples:
        if s["published"] >= high:
            break
        if not fresh(s, meta) or s["slot"] < latest:
            continue
        latest = s["slot"]
        if s["published"] < lo or latest <= entry["slot"]:
            continue
        block = header(ev, latest)
        if start + h <= block["blockTime"] < start + h + PLAN["window_s"]:
            require(
                all(
                    other["accounts"] == s["accounts"]
                    for other in samples
                    if other.get("slot") == latest
                ),
                "conflicting_snapshot",
            )
            return s, block
    raise ValueError("no_fresh_dual_window")


def independent(i, d, h, start, meta, samples, entry, ev):
    out = {"b": "?", "b_net": None, "own_net": None}
    try:
        s, block = probe(meta, samples, entry, start, h, ev)
        out.update(
            stamps(s, "b_"),
            b_time=block["blockTime"],
            b_parent=block["parentSlot"],
            b_block=block["blockhash"],
        )
        state = decode(s, i)
        require(
            state["created"] == d["created"] and state["mayhem"] == d["mayhem"],
            "curve_identity_changed",
        )
        out.update({"b_" + k: v for k, v in state.items()})
        flag, reason, value = liquidate(state, d["qty"])
        out.update(
            b=flag, b_reason=reason, b_net=None if value is None else value - d["debit"]
        )
        # Exact no-intervening-change scenario only. Never feed into primary B or ledger.
        if state["state_sha"] == d["state_sha"]:
            own = dict(
                state,
                x=state["x"] + d["principal"],
                rx=state["rx"] + d["principal"],
                y=state["y"] - d["qty"],
                ry=state["ry"] - d["qty"],
            )
            _, _, payout = liquidate(own, d["qty"])
            if payout is not None:
                out["own_net"] = payout - d["debit"]
    except INVALID as exc:
        out["b_reason"] = str(exc)[:96]
    return out


def compare(meta, samples, ev):
    entry = admission(meta, samples)
    decisions, outcomes = [], []
    locked = False
    for i, row in enumerate(meta["panel"]):
        d = dict(
            row,
            id=i,
            path=str(row["path"]),
            admitted=False,
            strict=False,
            activity="high" if row["count"] >= PLAN["active_cutoff"] else "low",
        )
        decisions.append(d)
        try:
            require(entry, "no_entry_snapshot")
            d.update(stamps(entry, "entry_"))
            require(
                all(
                    s["accounts"] == entry["accounts"]
                    for s in samples
                    if s.get("slot") == entry["slot"]
                    and s["published"] <= entry["published"]
                ),
                "entry_conflict",
            )
            d.update(decode(entry, i))
            d.update(enter(d))
            d.update(admitted=True, strict=not locked, reason="admitted")
            locked = True
        except INVALID as exc:
            d["reason"] = str(exc)[:96]
            continue
        try:
            b = header(ev, entry["slot"])
            d.update(
                entry_time=b["blockTime"],
                entry_parent=b["parentSlot"],
                entry_block=b["blockhash"],
            )
        except INVALID:
            pass  # Never discard admitted rows because reconciliation failed.
        for h in PLAN["horizons_s"]:
            result = {
                "id": i,
                "h": h,
                "debit": d["debit"],
                "qty": d["qty"],
                "activity": d["activity"],
                "strict": d["strict"],
            }
            outcomes.append(result)
            if "entry_time" not in d:
                result.update(
                    a="?",
                    b="?",
                    a_reason="entry_header",
                    b_reason="entry_header",
                    a_net=None,
                    b_net=None,
                    own_net=None,
                )
                continue
            result.update(archive(d, h, d["entry_time"], ev))
            result.update(
                independent(i, d, h, d["entry_time"], meta, samples, entry, ev)
            )
    return decisions, outcomes


def controls(meta, samples, ev, decisions, outcomes):
    """Stop on any unexplained discrepancy in a comparable, isolated swap."""
    from research.quote_validity.quote import ceilfee, exact_token_buy_principal

    checks = {}
    for r in outcomes:
        sig = r.get("a_signature")
        if r["a"] != "1" or (sig, r["id"]) in checks:
            continue
        if r["a_reason"] == "swap_fee_change":
            # This observed CPI uses a separate fee profile. Never price it as a user swap.
            require(
                r["a_caller"] == "MAyhSmzXzV1pTf7LsNkrNwkWKTo4ougAJ1PPg47MD4e"
                and (r["a_protocol"], r["a_creator"]) == (0, 0),
                "blocked: unexplained swap fee " + sig,
            )
            continue
        i = r["id"]
        hist = ev["history"][decisions[i]["curve"]]["result"]
        older = [s for s in samples if fresh(s, meta) and s["slot"] < r["a_slot"]]
        if not older:
            continue
        pre = max(older, key=lambda s: s["slot"])
        refs = [
            t
            for t in hist
            if t["err"] is None and pre["slot"] < t["slot"] <= r["a_slot"]
        ]
        if len(refs) != 1 or refs[0]["signature"] != sig:
            continue
        try:
            state = decode(pre, i)
        except INVALID:
            continue
        x, y, q, g = state["x"], state["y"], r["a_tokens"], r["a_amount"]
        sign = -1 if r["a_side"] == "sell" else 1
        if sign == -1:
            same = q * x // (y + q) == g
        elif "exact" in r["a_ix"]:
            # Exact quote in uses a different rounding convention from exact tokens.
            same = (g - 1) * y // (x + g - 1) == q
        else:
            same = exact_token_buy_principal(q, x, y, state["ry"]) == g
        require(
            same
            and r["a_x"] == x + sign * g
            and r["a_y"] == y - sign * q
            and r["a_protocol_fee"] == ceilfee(g, P)
            and r["a_creator_fee"] == ceilfee(g, C),
            "blocked: external amount/fee mismatch " + sig,
        )
        checks[(sig, i)] = {
            "id": i,
            "signature": sig,
            "pre_slot": pre["slot"],
            "slot": r["a_slot"],
            "ix": r["a_ix"],
            "side": r["a_side"],
            "mayhem": state["mayhem"],
        }
    return list(checks.values())
