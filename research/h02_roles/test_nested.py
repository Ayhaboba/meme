import unittest
from importlib.util import find_spec
from .nested import features,score
def p(i=1):
    return dict(mint_group=str(i),cohort="fit" if i<=4 else "test",decision_utc_ns=100*i,
       label_utc_ns=100*i+1,complete_prefix=True,clock_id="c",decision_ns=15,prefix_published_ns=13,
       age_s=i,reserve=40.,buys=[dict(identity=["s"+str(i),2,"m"],raw_id="r",
       proof=dict(clock="c",publication_ns=13,checked_role=dict(signature="s"+str(i),slot=2,mint="m",status="historical_exact",asof=True,owner="R")))],
       graph_clock="c",complete_prior_graph=True,graph_published_ns=12,edges=[],outcome="priced",net_usd=(-1.)**i)
class Nested(unittest.TestCase):
    def test_graph_available_and_reject_missing_roles(self):
        r=p();v,why=features(r);self.assertEqual(why,"ok");self.assertEqual(len(v),5)
        r["graph_published_ns"]=15;self.assertEqual(features(r)[1],"late_prior_graph")
        r["buys"][0]["proof"]=None;self.assertEqual(features(r)[1],"unresolved_role")
    def test_future_or_same_mint_edge_not_counted(self):
        r=p();r["buys"]=[dict(identity=["s"+u,2,"m"],raw_id=u,proof=dict(clock="c",publication_ns=13,
          checked_role=dict(signature="s"+u,slot=2,mint="m",status="historical_exact",asof=True,owner=u))) for u in "AB"]
        r["edges"]=[dict(clock="c",published_ns=15,other_mint="older",proven=True,u="A",v="B")]
        self.assertEqual(features(r)[0][-1],0.)
        r["edges"][0]["published_ns"]=13;r["edges"][0]["other_mint"]=r["mint_group"];self.assertEqual(features(r)[0][-1],0.)
        r["edges"][0]["other_mint"]="older";self.assertEqual(features(r)[0][-1],1.)
    @unittest.skipUnless(find_spec("sklearn"),"optional research dependency scikit-learn not installed")
    def test_four_models_on_common_support_and_maturity(self):
        rows=[p(i) for i in range(1,9)];rows[0]["label_utc_ns"]=599;rows[1]["mint_group"]=rows[-1]["mint_group"]
        result=score(rows);self.assertEqual(result["purged_fit"],2);self.assertEqual(len(result["scores"]),4)
        for r in rows:r["complete_prior_graph"]=False
        self.assertEqual(score(rows)["status"],"INSUFFICIENT_COMMON_SUPPORT")
if __name__=="__main__":unittest.main()
