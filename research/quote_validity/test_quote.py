import unittest
from dataclasses import replace
from research.quote_validity.quote import RULE, Order, Snapshot, exact_token_buy_principal, quote

S = Snapshot("M", True, RULE, True, False, 100, 103, 1000, 1000, 300, 900, 0, 0, True)
B = Order("M", "buy", 101, 1, 100, 110, 8, 5)


class QuoteValidity(unittest.TestCase):
    def refused(self, s=S, o=B, t=105):
        q = quote(s, o, t)
        self.assertEqual((q.status, q.out, q.wallet_sol_change), ("not_quoted", None, None))
        return q.reason

    def test_equal_spot_not_equal_execution(self):
        deep = replace(S, virtual_sol=10_000, virtual_tokens=10_000)
        self.assertEqual((quote(S, B, 105).out, quote(deep, B, 105).out), (90, 99))

    def test_own_posttrade_is_not_pretrade(self):
        later = replace(S, virtual_sol=1100, virtual_tokens=910)
        self.assertEqual(quote(later, B, 105).out, 75)  # a distinct order after this state
        self.assertEqual(self.refused(replace(later, before_order_proven=False)), "no_pretrade_open_curve")

    def test_fee_stress_and_side_specific_network(self):
        self.assertEqual(quote(replace(S, protocol_bps=1100), B, 105).out, 81)
        self.assertEqual(quote(S, B, 105).wallet_sol_change, -106)  # reserve 101+5, not a fill
        sell = replace(B, side="sell", amount=100)
        self.assertEqual(quote(S, sell, 105).out, 90)
        q = quote(replace(S, protocol_bps=100, creator_bps=100), sell, 105)
        self.assertEqual((q.out, q.wallet_sol_change), (88, 83))  # fees rounded separately

    def test_independent_fee_rounding_buy(self):
        # 101*10000//10002=100; two separate fees round up to 2, costing 102.
        # Step 3 corrects net to 99; x:y=1000:10000 highlights the 1-lamport error.
        s = replace(S, virtual_tokens=10000, real_tokens=9000, protocol_bps=1, creator_bps=1)
        self.assertEqual(quote(s, B, 105).out, 892)

    def test_real_capacity_and_limit_are_not_chart(self):
        self.assertEqual(self.refused(replace(S, real_tokens=89)), "insufficient_real_tokens_for_full_quote")
        self.assertEqual(self.refused(replace(S, real_sol=89), replace(B, side="sell", amount=100)), "insufficient_real_sol")
        self.refused(S, replace(B, min_output=91))
        self.assertEqual(quote(replace(S, real_tokens=90), replace(B, min_output=90), 105).out, 90)

    def test_deadlines_and_local_availability_on_both_sides(self):
        for side in ("buy", "sell"):
            o = replace(B, side=side)
            self.refused(S, o, 102)  # received but not yet proved/decoded
            self.refused(S, replace(o, max_age_ms=4))
            self.refused(S, replace(o, not_before_ms=106))
            self.refused(S, replace(o, expires_ms=104))
            self.assertIsNotNone(quote(S, replace(o, not_before_ms=105, expires_ms=105, max_age_ms=5), 105).out)

    def test_bad_evidence_does_not_become_a_fill(self):
        for fields in ({"complete": True}, {"complete": None}, {"real_tokens": 0},
                       {"fee_schedule_verified": None}, {"native_curve_verified": False},
                       {"rule": "pump-swap"}, {"mint": "OTHER"}, {"protocol_bps": None},
                       {"virtual_sol": 2**64}, {"virtual_tokens": 1000.0}, {"real_sol": True},
                       {"creator_bps": 10001}, {"real_sol": 1001}):
            with self.subTest(fields=fields):
                self.refused(replace(S, **fields))
        self.refused(S, replace(B, network_lamports=None))
        self.refused(S, replace(B, side="something_else"))
        self.refused(S, replace(B, amount=1))

    def test_historical_exact_token_buy_not_exact_sol_in(self):
        # Independent preceding event 2buW...; exact-token BUY 37uP... (report).
        self.assertEqual(exact_token_buy_principal(35_323_892_704, 30_000_000_003,
                          1_073_000_000_000_000, 793_100_000_000_000), 987_653)
        for args in ((2, 9, 10, 1), (10, 9, 10, 10), (True, 9, 10, 5)):
            with self.assertRaises(ValueError):
                exact_token_buy_principal(*args)

    def test_historical_sell_math_not_receipt_timing(self):
        # Independent previous event, same slot, index 891 -> sell at index 892.
        # Synthetic local clock below ONLY exercises arithmetic; archive has no receipt clock.
        s = replace(S, virtual_sol=30_000_987_655, virtual_tokens=1_072_964_676_107_294,
                    real_sol=987_655, real_tokens=793_064_676_107_294,
                    protocol_bps=95, creator_bps=30)
        o = replace(B, side="sell", amount=35_323_892_706, network_lamports=5_000)
        self.assertEqual(quote(s, o, 105).out, 975_306)
        self.assertEqual(975_306 + 9_383 + 2_963, 987_652)  # gross curve debit
        self.assertEqual(975_306 - 5_000 - 9_600_000, -8_629_694)  # unrelated outflow
