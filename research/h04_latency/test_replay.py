from unittest import TestCase

from .replay import account, observed_pick, prefix, random_paths

def tick(t, slot, ix=0, buy=True):
    return (t,'unused',buy,1.,48.,2e-7,slot,0,ix)

class ReplayTests(TestCase):
    def test_published_prefix_and_live_time_not_inferred(self):
        rows=[tick(t,100+t,buy=True) for t in range(10,18)]
        ts=[r[0] for r in rows]
        self.assertEqual(prefix(rows,ts,18,0),(48.,8,True))
        self.assertEqual(prefix(rows,ts,18,2),(48.,6,False))
        ext=rows+[tick(18,999)]
        self.assertEqual(prefix(ext,ts+[18],18,0),prefix(rows,ts,18,0))

    def test_observed_token_slots_not_seconds(self):
        rows=[tick(1,10,0),tick(1,10,1),tick(1,14),tick(2,20),tick(3,25)]
        ts=[r[0] for r in rows]
        self.assertEqual(observed_pick(rows,ts,1,2,1),(2,None))
        self.assertEqual(observed_pick(rows,ts,1,2,2),(3,None))
        self.assertEqual(observed_pick(rows,ts,1,2,3),(None,'no_distinct_observed_slot_in_window'))

    def test_unordered_window_is_unpriced(self):
        rows=[tick(1,11),tick(2,10)]
        self.assertEqual(observed_pick(rows,[1,2],1,2,0),(None,'ambiguous_archive_order'))

    def test_unknown_locks_and_is_not_a_sale(self):
        a=dict(t=10,o={(.75,0):('unknown_exit','no_archive_event',11,None,None,.1)})
        b=dict(t=30,o={(.75,0):('priced',None,31,37,2.,.1)})
        r=account([a,b],[0,1],.75,0)
        self.assertEqual((r['free_usd'],r['locked_usd'],r['unknown_exit'],r['policy_skip']),(999.25,.75,1,1))
        self.assertNotIn('priced',r)

    def test_random_never_matches_later_decision(self):
        rows=[
            dict(t=10,p={0:(50.,9,True)},o={(.75,0):('priced',None,11,17,1.,.1)}),
            dict(t=11,p={0:(50.,9,False)},o={(.75,0):('priced',None,12,18,20.,.1)}),
        ]
        _,paths,_,n=random_paths(rows,.75,0,0,n=16)
        self.assertEqual(n,0)
        self.assertEqual({r['free_usd'] for r in paths},{1001.})

class TimingTests(TestCase):
    def test_partial_run_rejected(self):
        from .timing import summarize
        with self.assertRaises(ValueError):
            summarize([{'k':'start','clock':'a'}])

    def test_claim_no_percentile_from_one_document(self):
        from .timing import summarize
        fields=dict(clock='a',sig='sig',slot=1,mint='mint')
        summary=summarize([
            dict(k='start',clock='a'),
            dict(k='raw',rx=0,decoded=100,pub=200,**fields),
            dict(k='proof',native=True,non_native=False,submitted=300,
                 rx=500,ready=600,pub=700,**fields),
            dict(k='end'),
        ])
        self.assertEqual(summary['successful_native_documents'],1)
        self.assertIsNone(summary['raw_receive_to_native_proof_publication']['p95_ms'])
        self.assertNotIn('sig',str(summary))
