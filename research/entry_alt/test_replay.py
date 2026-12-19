import unittest
from replay import block_ci, churn, evaluate, execution, ledger, quote, CUTOFF, SCENARIOS

def row(t,w="a",buy=True,v=2,p=.00001):
    return t,w,buy,v,35.,p


class Tests(unittest.TestCase):
    def test_churn_not_direction_or_address_count(self):
        clean=[row(1,"a"),row(2,"b",False)]
        recycled=[row(1,"a"),row(2,"a",False)]
        self.assertEqual(churn(clean),0.)
        self.assertEqual(churn(recycled),1.)
        self.assertIsNone(churn([row(1,"")]))

    def test_ambiguous_second_fails_closed(self):
        self.assertIsNone(quote([row(2),row(2,p=.1),row(3)],2,3))
        self.assertIsNone(quote([row(4)],2,3))
        self.assertEqual(quote([row(2),row(2)],2,3)[0],2)

    def test_future_and_unknown(self):
        self.assertEqual(execution([row(1),row(4)],0,SCENARIOS["base"]),("miss",0.))
        self.assertEqual(execution([row(2),row(11)],0,SCENARIOS["base"]),("unknown",-.75))
        out=ledger([("miss",0),("unknown",-.75),("priced",10)])
        self.assertEqual((out["available_cash"],out["locked"],out["blocked_unknown"]),(19.25,.75,1))
        self.assertEqual(out["known_pnl"],0.)

    def test_causal_matched_pair_and_no_support_flag(self):
        t=CUTOFF+20
        def tape(seller):
            return [row(t-20), row(t-4,"a"), row(t-3,"a"), row(t-2,"a"),
                    row(t-1,seller,False), row(t+2), row(t+7), row(t+20)]
        report=evaluate({"clean":tape("b"),"control":tape("a")})
        self.assertEqual(report["matched_slots"],1)
        self.assertEqual(report["base"]["candidate"]["priced"],1)
        self.assertEqual(report["base"]["paired_vs_uniform_random"]["mean"],0.)
        na=evaluate({"clean":tape("b")})
        self.assertEqual(na["status"],"insufficient_common_support")
        self.assertIsNone(na["random_paths"])

    def test_cost_and_blocks(self):
        trades=[row(2),row(3),row(7),row(9)]
        self.assertLess(execution(trades,0,SCENARIOS["base"])[1],0)
        self.assertLess(execution(trades,0,SCENARIOS["adverse"])[1],execution(trades,0,SCENARIOS["base"])[1])
        self.assertIsNone(block_ci([(100,.1),(101,.2)])["interval"])

if __name__=="__main__":
    unittest.main()
