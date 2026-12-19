import unittest
from dataclasses import replace

from research.curve_fee.reconcile import Evidence, reconcile


BUY = Evidence("buy", True, True, True, True, True, 987653, 9383, 0,
               2963, 4691, 5000, 3_000_000, 1_995_001)


class FeeReconciliation(unittest.TestCase):
    def test_cashback_buy_and_buyback_not_additive(self):
        r = reconcile(BUY)
        self.assertEqual((r.status, r.trade_fee_lamports, r.wallet_network_lamports,
                          r.wallet_drag_lamports, r.wallet_delta_lamports),
                         ("exact", 12346, 5000, 17346, -1004999))

    def test_sell_third_party_payer(self):
        e = replace(BUY, side="sell", wallet_is_payer=False, wallet_post_lamports=3975307)
        r = reconcile(e)
        self.assertEqual((r.status, r.trade_fee_lamports, r.wallet_network_lamports),
                         ("exact", 12346, 0))

    def test_missing_is_not_zero(self):
        for k in ("cashback_lamports", "buyback_lamports", "creator_lamports",
                  "tx_network_lamports", "wallet_is_payer", "wallet_post_lamports"):
            self.assertEqual(reconcile(replace(BUY, **{k: None})).status, "unknown")

    def test_unproven_quote_or_isolation(self):
        for k in ("native_sol_verified", "program_verified", "finalized_success",
                  "isolated_wallet_movement"):
            self.assertEqual(reconcile(replace(BUY, **{k: False})).status, "unknown")

    def test_zeroed_cashback_or_duplicated_buyback_fail(self):
        for e in (replace(BUY, cashback_lamports=0),
                  replace(BUY, protocol_lamports=9383 + 4691),
                  replace(BUY, buyback_lamports=9384),
                  replace(BUY, wallet_post_lamports=BUY.wallet_post_lamports - 1)):
            self.assertEqual(reconcile(e).status, "mismatch")

    def test_no_float_or_bool_amount(self):
        for amount in (True, 987653.0, -1):
            self.assertEqual(reconcile(replace(BUY, curve_lamports=amount)).status, "unknown")


if __name__ == "__main__":
    unittest.main()
