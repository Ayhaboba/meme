import unittest
from dataclasses import replace
from research.bank1000 import rules
from research.sequence_retrain import run as harness
from research.marathon_execution import bank


class Bank1000(unittest.TestCase):
    def test_strict_and_exceptions_are_separate(self):
        p=replace(bank.BASE,positions=5,sticky_unknown=False,reset_daily=True,lot=2,capital=100)
        self.assertEqual(rules.strict_plan(p,37.5),
                         replace(bank.BASE,capital=1000,lot=37.5))
        self.assertEqual(rules.original_sensitivity_plan(p,37.5),p)

    def test_fixed_size_cash_and_unknown_never_unlocks(self):
        old=(harness.INITIAL_USD,harness.LOT_USD)
        try:
            harness.INITIAL_USD,harness.LOT_USD=1000,37.5
            first=harness.Row.from_record(dict(id='i',mint='a',venue='v',tier='archive_proxy',source='s',
                decision_time=50,step_times=[49],steps=[[0]*7],status='unknown',
                entry_time=51,deadline_time=61,exit_available=False,label_ready_time=61))
            second=replace(first,id='j',mint='b',decision_time=300,entry_time=301,deadline_time=311)
            r=harness.run_account([first,second],{'i','j'})
            self.assertEqual(r['free_usd'],962.5)
            self.assertEqual(r['locked_principal_usd'],37.5)
            self.assertEqual(r['counts']['busy'],1)
        finally:
            harness.INITIAL_USD,harness.LOT_USD=old

    def test_count_is_exact_previous_manifest(self):
        self.assertEqual(sum(rules.BANKS.values()),866)


if __name__=='__main__':
    unittest.main()
