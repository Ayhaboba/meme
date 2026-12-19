"""Network-free controls. No production data files required."""

import base64
import struct
import unittest

from .compare import compare
from .curve import LOT, TOKEN, decode, enter, liquidate
from .evidence import NS, admission
from .observe import FEE_PROGRAM, PUMP, rpc
from .report import summary


def mock_accounts(change=False, complete=False, special=False):
    def make(n, tag):
        b = bytearray(n)
        b[:8] = bytes.fromhex(tag)
        return b

    g = make(1104, "a7e8e8b1c86c727f")
    g[8] = 1
    f = make(4097, "8f3492bbdb7b4c9b")
    struct.pack_into(
        "<QQQIQQQQQ", f, 41, 0, 95, 30, 1, 0, 0, 0, 96 if change else 95, 30
    )
    b = make(206, "17b7f83760d8ac60")
    struct.pack_into(
        "<QQQQQ?", b, 8, 10**12, 40 * 10**9, 5 * 10**11, 10**10, 10**12, complete
    )
    b[49] = b[166] = 1
    b[124] = int(special)
    mint = bytearray(82)
    mint[44:46] = bytes([6, 1])
    return [
        {
            "owner": owner,
            "data": [base64.b64encode(raw).decode(), "base64"],
            "executable": False,
            "lamports": 10**11,
        }
        for owner, raw in ((PUMP, g), (FEE_PROGRAM, f), (PUMP, b), (TOKEN, mint))
    ]


def sample(t, slot, **options):
    return {
        "number": t,
        "sent": (t - 1) * NS,
        "published": t * NS,
        "received": t * NS,
        "decoded": t * NS,
        "slot": slot,
        "accounts": mock_accounts(**options),
        "clock": "one",
    }


def hist(sig, slot, stamp):
    return {
        "signature": sig,
        "slot": slot,
        "blockTime": stamp,
        "err": None,
        "confirmationStatus": "finalized",
    }


class QuietExit(unittest.TestCase):
    def setUp(self):
        self.entry = sample(2, 20)
        self.exit = sample(7, 25)
        self.anchor = hist("sig", 10, 90)
        self.panel = {
            "slot": 10,
            "signature": "sig",
            "mint": "m",
            "curve": "c",
            "path": [1, 2],
            "count": 1,
        }
        self.meta = {
            "start": 0,
            "clock": "one",
            "blocks": [{"slot": 10}],
            "panel": [self.panel],
        }
        self.ev = {
            "watermark": 200,
            "history": {"c": {"result": [self.anchor]}},
            "headers": {
                str(i): {
                    "result": {
                        "parentSlot": i - 1,
                        "blockhash": "hash",
                        "blockTime": i + 80,
                    }
                }
                for i in (20, 25, 200)
            },
        }

    def main_row(self, *samples):
        d, rows = compare(self.meta, [self.entry, *samples], self.ev)
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({r["qty"] for r in rows}), 1)
        self.assertTrue(d[0]["strict"])
        return next(r for r in rows if r["h"] == 5)

    def test_silence_with_fresh_identical_data(self):
        r = self.main_row(self.exit)
        self.assertEqual((r["a"], r["b"]), ("0", "1"))
        self.assertLess(r["own_net"], 0)
        self.assertLessEqual(r["debit"], LOT)

    def test_missing_rpc_no_fill_forward(self):
        self.assertEqual(self.main_row()["b"], "?")
        self.assertEqual(self.main_row(dict(self.exit, clock="two"))["b"], "?")
        self.assertEqual(self.main_row(dict(self.exit, slot=20))["b"], "?")

    def test_deadlines_and_clock(self):
        self.assertEqual(self.main_row(dict(self.exit, published=11 * NS))["b"], "?")
        self.assertEqual(self.main_row(dict(self.exit, received=8 * NS))["b"], "?")
        self.assertIsNone(admission(self.meta, [sample(12, 21)]))
        self.ev["headers"]["25"]["result"]["blockTime"] = 109
        self.assertEqual(self.main_row(self.exit)["b"], "?")

    def test_unsupported_fee_never_treated_as_zero(self):
        self.assertEqual(
            self.main_row(sample(7, 25, change=True))["b_reason"], "fee_profile"
        )
        self.assertEqual(self.main_row(sample(7, 25, special=True))["b"], "?")

    def test_complete_or_insufficient(self):
        self.assertEqual(self.main_row(sample(7, 25, complete=True))["b"], "0")
        state = decode(self.entry, 0)
        self.assertEqual(liquidate(dict(state, rx=0), enter(state)["qty"])[0], "0")

    def test_history_gap(self):
        self.ev["history"]["c"]["result"] = []
        self.assertEqual(self.main_row(self.exit)["a"], "?")

    def test_same_slot_unordered(self):
        self.ev["history"]["c"]["result"] = [
            hist("a", 25, 105),
            hist("b", 25, 105),
            self.anchor,
        ]
        self.assertEqual(self.main_row(self.exit)["a_reason"], "same_slot_ambiguity")

    def test_conflicting_account(self):
        self.assertEqual(
            self.main_row(self.exit, sample(8, 25, complete=True))["b"], "?"
        )

    def test_missing_header_does_not_remove_position(self):
        self.ev["headers"].pop("20")
        r = self.main_row(self.exit)
        self.assertEqual((r["a"], r["b"]), ("?", "?"))

    def test_bounds_and_lock(self):
        r = self.main_row(self.exit)
        s = summary([r, dict(r, b="?", b_net=None, strict=False, activity="high")])
        self.assertEqual((s["lower"], s["upper"]), (0.5, 1))
        self.assertEqual(s["a_ledger"]["status"], "locked")
        self.assertFalse(s["coverage_pass"])
        self.assertIsNone(summary([])["upper"])
        with self.assertRaises(ValueError):
            summary([r, r])

    def test_refuse_mutations(self):
        with self.assertRaises(ValueError):
            rpc("sendTransaction", [])

    def test_isolated_control_fails_on_one_lamport(self):
        from research.quote_validity.quote import ceilfee

        from .compare import controls

        self.ev["history"]["c"]["result"] = [hist("external", 25, 105), self.anchor]
        x, y, qty = 40 * 10**9, 10**12, 10**9
        g = x * qty // (y + qty)
        r = {
            "id": 0,
            "a": "1",
            "a_slot": 25,
            "a_signature": "external",
            "a_reason": "post_swap_proxy",
            "a_amount": g,
            "a_ix": "sell",
            "a_side": "sell",
            "a_x": x - g,
            "a_y": y + qty,
            "a_tokens": qty,
            "a_protocol_fee": ceilfee(g, 95),
            "a_creator_fee": ceilfee(g, 30),
        }
        args = (self.meta, [self.entry], self.ev, [self.panel])
        self.assertEqual(len(controls(*args, [r, r])), 1)
        with self.assertRaisesRegex(ValueError, "blocked"):
            controls(*args, [dict(r, a_amount=g + 1)])

    def test_two_entries_only_first_reserves_capital(self):
        self.meta["panel"].append(dict(self.panel, mint="other"))
        for s in (self.entry, self.exit):
            s["accounts"].extend(s["accounts"][2:])
        decisions, rows = compare(self.meta, [self.entry, self.exit], self.ev)
        self.assertEqual([d["strict"] for d in decisions], [True, False])
        self.assertEqual(len(rows), 18)

    def test_token_owner_and_native_mint(self):
        self.exit["accounts"][3]["owner"] = PUMP
        self.assertEqual(self.main_row(self.exit)["b"], "?")
        s = sample(7, 25)
        b = bytearray(base64.b64decode(s["accounts"][2]["data"][0]))
        b[83] = 1
        s["accounts"][2]["data"][0] = base64.b64encode(b).decode()
        self.assertEqual(self.main_row(s)["b_reason"], "not_native_root")
