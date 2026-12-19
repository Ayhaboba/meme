"""One narrow Pump native-SOL profile. Raw units throughout."""

import base64
from decimal import Decimal
from struct import unpack_from

from research.quote_validity.quote import ceilfee, exact_token_buy_principal

from .observe import FEE_PROGRAM, PLAN, PUMP, digest

TOKEN_2022 = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"
TOKEN = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
LOT = int(Decimal(str(PLAN["usd_lot"])) * 10**9 / Decimal(str(PLAN["usd_per_sol"])))
NETWORK = PLAN["network_lamports_each"]
P, C = PLAN["fee_bps"]


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def raw(a, owner, size=None, tag=None):
    require(a and a["owner"] == owner and a["executable"] is False, "missing_or_owner")
    require(a["data"][1] == "base64", "encoding")
    b = base64.b64decode(a["data"][0], validate=True)
    require(a.get("space", len(b)) == len(b), "truncated_account")
    if size:
        require(len(b) == size and b[:8].hex() == tag, "unsupported_layout")
    return b


def mint_check(account):
    owner = account and account["owner"]
    require(owner in (TOKEN_2022, TOKEN), "unsupported_token_program")
    b = raw(account, owner)
    require(len(b) >= 82 and b[44:50] == bytes([6, 1, 0, 0, 0, 0]), "mint_flags")
    if len(b) > 82:
        require(owner == TOKEN_2022 and len(b) >= 166 and b[165] == 1, "mint_layout")
        pos = 166
        seen = set()
        while pos < len(b):
            require(pos + 4 <= len(b), "short_tlv")
            kind, size = unpack_from("<HH", b, pos)
            require(kind in (18, 19) and kind not in seen, "unsupported_extension")
            seen.add(kind)
            pos += 4 + size
            require(pos <= len(b), "bad_tlv")


def decode(sample, i):
    accounts = sample["accounts"]
    g = raw(accounts[0], PUMP, 1104, "a7e8e8b1c86c727f")
    f = raw(accounts[1], FEE_PROGRAM, 4097, "8f3492bbdb7b4c9b")
    require(
        g[8] == 1
        and unpack_from("<QQQI", f, 41) == (0, P, C, 1)
        and unpack_from("<QQQQQ", f, 69) == (0, 0, 0, P, C),
        "fee_profile",
    )
    a = accounts[2 + 2 * i]
    b = raw(a, PUMP, 206, "17b7f83760d8ac60")
    mint_check(accounts[3 + 2 * i])
    require(b[83:115] == bytes(32) and b[141] == 0, "not_native_root")
    created = unpack_from("<Q", b, 166)[0]
    require(0 < created < sample["slot"], "creation_slot_or_legacy")
    require(
        b[49:81] != bytes(32)
        and b[115:123] == bytes(8)
        and b[82] == b[124] == 0
        and b[81] in (0, 1),
        "special_fee_mode",
    )
    y, x, ry, rx, supply, complete = unpack_from("<QQQQQB", b, 8)
    require(
        complete in (0, 1)
        and 0 < supply
        and 0 < y
        and 0 < x
        and ry <= y
        and rx <= x
        and rx <= a["lamports"]
        and (complete or ry > 0),
        "invalid_reserves",
    )
    return {
        "x": x,
        "y": y,
        "rx": rx,
        "ry": ry,
        "complete": bool(complete),
        "mayhem": bool(b[81]),
        "created": created,
        "decimals": 6,
        "quote": "SOL",
        "protocol_bps": P,
        "creator_bps": C,
        "owner": PUMP,
        "state_sha": digest(b),
        "block0_bps": unpack_from("<Q", g, 1096)[0],
    }


def fees(gross):
    return ceilfee(gross, P) + ceilfee(gross, C)


def enter(state):
    require(not state["complete"], "closed_at_entry")
    x, y = state["x"], state["y"]
    # Largest exact-token order within the all-in lot. No partial lots at graduation.
    lo, hi = 0, y
    while lo + 1 < hi:
        q = (lo + hi) // 2
        base = q * x // (y - q) + 1
        if base + fees(base) + NETWORK <= LOT:
            lo = q
        else:
            hi = q
    require(0 < lo < state["ry"], "dust_or_exhaustion")
    base = exact_token_buy_principal(lo, x, y, state["ry"])
    return {"qty": lo, "principal": base, "debit": base + fees(base) + NETWORK}


def liquidate(state, qty):
    if state["complete"]:
        return "0", "complete", None
    gross = qty * state["x"] // (state["y"] + qty)
    if gross > state["rx"]:
        return "0", "insufficient_real_sol", None
    if gross <= fees(gross):
        return "0", "dust", None
    return "1", "quote_only", gross - fees(gross) - NETWORK
