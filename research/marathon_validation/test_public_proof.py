import unittest

from research.marathon_validation.public_proof import SOL, choose, horizons, valid_latency


class PublicProbeControls(unittest.TestCase):
    def test_select_provider_order_ignores_outcomes_and_wrong_asset(self):
        def row(m, quote=SOL, dex="pumpfun", chain="solana",price=None):
            return {"chainId":chain,"dexId":dex,"baseToken":{"address":m},
                    "quoteToken":{"address":quote},"priceUsd":price}
        candidates=["wrong","first","wrong2","second","third"]
        records=[row("third",price="99999"),row("second",price=".001"),
                 row("wrong","USDC"),row("first",price="0"),row("wrong2",dex="pumpswap")]
        self.assertEqual(choose(candidates,records),["first","second"])
        self.assertEqual(choose(candidates,list(reversed(records))),["first","second"])

    def test_ns_order_and_inclusive_horizon(self):
        rows=[{"received":0,"decoded":1,"proof":3_000_000_000,"handoff":3_000_000_001},
              {"received":0,"decoded":1,"proof":None,"handoff":None}]
        h=horizons(rows)
        self.assertEqual(h["proof"]["within_s"],{"1":0,"3":1,"10":1})
        self.assertEqual(h["handoff"]["within_s"],{"1":0,"3":0,"10":1})
        self.assertEqual(h["decoded"]["fractions_among_sampled"],{"1":1.0,"3":1.0,"10":1.0})
        self.assertEqual(h["proof"]["fractions_among_sampled"],{"1":0.0,"3":.5,"10":.5})
        self.assertEqual(horizons([])["proof"]["fractions_among_sampled"],{"1":None,"3":None,"10":None})

    def test_late_old_and_handoff_before_proof_rejected(self):
        z={"received":10,"decoded":20,"proof":19,"handoff":18}
        self.assertIsNone(valid_latency(z,"proof"))
        self.assertIsNone(valid_latency(z,"handoff"))
        self.assertIsNone(valid_latency({"received":1,"decoded":0},"decoded"))

if __name__=="__main__":
    unittest.main()
