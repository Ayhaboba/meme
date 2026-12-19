import tempfile
import unittest
from pathlib import Path

from execution_matrix import SCENARIOS, block_interval, outcome, report, verify_source
from strategy import SIZE
from walk_forward import outcome as old_outcome


class ExecutionMatrixTests(unittest.TestCase):
    def setUp(self):
        self.low,self.base,self.adverse=SCENARIOS

    def test_base_matches_frozen_simulator(self):
        tape=[(12,'b',True,1.,40.,1e-8),(17,'s',False,1.,40.,1.02e-8)]
        status,pnl=outcome(tape,10,self.base)
        expected_status,expected_pnl=old_outcome(tape,10)
        self.assertEqual(status,expected_status)
        self.assertAlmostEqual(pnl,expected_pnl,places=14)

    def test_exit_delay_and_expiry_are_separate(self):
        fill=(13,'b',True,1.,40.,1e-8)
        early=(18,'s',False,1.,40.,100e-8)
        boundary=(22,'s',False,1.,40.,1e-8)
        late=(23,'s',False,1.,40.,100e-8)
        self.assertEqual(outcome([fill,early,late],10,self.adverse),('unknown_exit',-SIZE))
        self.assertEqual(outcome([fill,early,boundary,late],10,self.adverse)[0],'priced')
        self.assertLess(outcome([fill,early,boundary,late],10,self.adverse)[1],0)

    def test_venue_and_archive_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dummy.zip'
            p.write_bytes(b'wrong input cannot produce results')
            with self.assertRaisesRegex(ValueError,'unsupported research venue'):
                verify_source(p,'pumpswap')
            with self.assertRaisesRegex(ValueError,'not the pinned'):
                verify_source(p)

    def test_unknown_coverage_and_wait(self):
        rows=[('a',100,(), 'priced',.2),('b',900,(),'unknown_exit',-SIZE),('c',950,(),'no_entry',0.)]
        fixed=report(rows,[True,True,True])
        self.assertEqual((fixed['priced'],fixed['unknown'],fixed['no_entry']),(1,1,1))
        self.assertAlmostEqual(fixed['fill_share_of_attempts'],2/3)
        self.assertEqual(fixed['priced_share_of_fills'],.5)
        self.assertAlmostEqual(fixed['stress_pnl_usd'],-1.8)
        self.assertAlmostEqual(fixed['known_pnl_usd'],.2)
        wait=report(rows,[False,False,False])
        self.assertEqual(wait['no_signal'],3)
        self.assertEqual(wait['stress_usd_per_opportunity_interval'],dict(blocks=2,low=0.,high=0.))
        no_ci=block_interval(rows[:1],[True])
        self.assertIsNone(no_ci['low'])
