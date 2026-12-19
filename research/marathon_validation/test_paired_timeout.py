import unittest

from research.marathon_validation.paired_timeout import ENDPOINTS, SIGNATURES, BUDGETS, analyze, schedule, summarize
from test_live_clock_integration import sample


class PairedTimeoutControls(unittest.TestCase):
    def test_schedule_is_complete_deterministic_and_fixed(self):
        plan=list(schedule())
        self.assertEqual(plan,list(schedule()))
        self.assertEqual(len(plan),18)
        self.assertEqual(set(plan),{(s,e,b) for s in SIGNATURES for e in ENDPOINTS for b in BUDGETS})
        for i in range(0,len(plan),6):
            self.assertEqual(len({s for s,_,_ in plan[i:i+6]}),1)

    def test_native_parser_reference(self):
        sig,logs,rpc=sample(100)
        rpc["result"]["blockTime"]=100
        self.assertEqual(analyze(rpc,sig),("exact_record","native_verified"))
        self.assertEqual(analyze(rpc,"other"),("wrong_signature",None))
        self.assertEqual(analyze({"id":1,"result":None},sig),("null",None))
        self.assertEqual(analyze({"id":1,"error":{}},sig),("rpc_error",None))

    def test_separate_transport_and_parser_denominators(self):
        rows=[dict(endpoint="a",budget_s=.65,result="transport_timeout",parser=None),
              dict(endpoint="a",budget_s=.65,result="exact_record",parser="native_not_verified")]
        self.assertEqual(summarize(rows),{"a/0.65":{"n":2,"transport_timeout":1,"exact_record":1,"parser_native_not_verified":1}})


if __name__=="__main__":
    unittest.main()
