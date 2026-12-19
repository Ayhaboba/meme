import json
from pathlib import Path
import tempfile
import unittest

from . import run


def record(i, t, status='closed', net=.1, tier='synthetic', **kwargs):
    out=dict(id=f'r{i}',mint=f'mint{i}',venue='pump',tier=tier,source='test_fixture',
             decision_time=t,steps=[[.5]*7,[.6]*7],step_times=[t-2,t-1],
             net_return=net if status=='closed' else None,
             exit_available=True if status=='closed' else False if status=='unknown' else None,
             label_ready_time=t+4, status=status,
             entry_time=t+1 if status != 'no_fill' else None,
             exit_time=t+3 if status=='closed' else None, deadline_time=t+4,depth_sol=36.)
    return out|kwargs


class HarnessTest(unittest.TestCase):
    def test_strict_clock_and_archive_boundary_removal(self):
        with self.assertRaisesRegex(ValueError,'noncausal'):
            run.Row.from_record(record(1,100,step_times=[98,101]))
        with self.assertRaisesRegex(ValueError,'strictly prior'):
            run.Row.from_record(record(1,100,step_times=[98,100]))
        a=run.Row.from_record(record(1,100,tier='archive_proxy',step_times=[98,100]))
        self.assertEqual(a.step_times,(98,))
        self.assertAlmostEqual(a.steps[0][0],.5)

    def test_unknown_locks_with_no_sell_credit(self):
        a,b=[run.Row.from_record(r) for r in (record(1,100,status='unknown'),record(2,110))]
        z=run.run_account([a,b],{a.id,b.id})
        self.assertEqual(z['counts']['busy'],1)
        self.assertEqual(z['counts']['priced_exits'],0)
        self.assertEqual(z['free_usd'],19.25)
        self.assertEqual(z['locked_principal_usd'],.75)
        self.assertEqual(z['priced_pnl_usd'],0.)
        self.assertEqual(z['stress_zero_recovery_net_usd'],-.75)

    def test_same_second_cannot_reuse_cash(self):
        rr=[run.Row.from_record(record(i,t)) for i,t in enumerate([100,103,104])]
        out=run.run_account(rr,{r.id for r in rr})
        self.assertEqual(out['counts']['priced_exits'],2)
        self.assertEqual(out['counts']['busy'],1)
        self.assertAlmostEqual(out['priced_pnl_usd'],.15)

    def test_downside_and_fee_inclusive_no_double_charge(self):
        r=run.Row.from_record(record(1,100,entry_extra_cost_usd=.005,net=.2))
        plain=run.run_account([r],{r.id})
        stress=run.run_account([r],{r.id},.02)
        self.assertAlmostEqual(plain['free_usd'],20.15)
        self.assertAlmostEqual(stress['free_usd'],20.135)
        self.assertAlmostEqual(plain['without_best_priced_pnl_usd'],0.)

    def test_no_fill_has_no_conditional_label(self):
        rules=dict(status='no_fill',exit_available=False)
        with self.assertRaisesRegex(ValueError,'no conditional'):
            run.Row.from_record(record(1,100,**rules))
        a,b=[run.Row.from_record(r) for r in (record(1,100,'no_fill'),record(2,102))]
        self.assertEqual(run.run_account([a,b],{a.id,b.id})['counts']['busy'],1)

    def test_temporal_purge_and_no_short_interval(self):
        a=run.Row.from_record(record(1,999))
        self.assertFalse(run.confirmed_before(a,1003))
        self.assertTrue(run.confirmed_before(a,1004))
        rr=[a,run.Row.from_record(record(2,1010))]
        self.assertIsNone(run.day_interval(rr,{a.id},4,2026)['p95_interval_usd'])

    def test_matched_random_retains_unpriced(self):
        a,b=[run.Row.from_record(r) for r in (record(1,100),record(2,120,'unknown'))]
        c=run.Row.from_record(record(3,120,'closed',depth_sol=64.))
        x=run.control([a,b,c],{a.id},60,2026)
        self.assertEqual(x['alternative_rows'],1)
        self.assertLess(x['base']['free_usd_p05'],20.)
        self.assertEqual(x,run.control([a,b,c],{a.id},60,2026))

    def test_rounding_keeps_wait_over_no_improvement(self):
        a=run.Row.from_record(record(1,100,net=-.02))
        b=run.Row.from_record(record(2,200,net=.20))
        self.assertIsNone(run.freeze_policy([a],[(.8,.99)]))
        self.assertEqual(run.freeze_policy([b],[(.8,.99)]),(0.,.75))

    def test_corpus_hash_temporal_boundary_and_duplicate_mint(self):
        with tempfile.TemporaryDirectory() as parent:
            p=Path(parent)/'rows.jsonl'
            rr=[record(1,100),record(2,140,mint='mint1'),
                record(3,86430),record(4,86440)]
            p.write_text('\n'.join(json.dumps(a) for a in rr)+'\n')
            rr,rej,_=run.load_records(p,allowed_tier='synthetic')
            self.assertEqual(rej['later_opportunity_same_mint'],1)
            t,v,x,*_=run.chronological_split(rr,86430,86440)
            self.assertEqual([len(t),len(v),len(x)],[1,1,1])

    def test_cli_frozen_output(self):
        with tempfile.TemporaryDirectory() as parent:
            p=Path(parent)/'rows.jsonl'; q=Path(parent)/'out.json'; f=Path(parent)/'freeze.json'
            rr=[record(i+1, 100+i*300+(i//3)*86400, 'unknown' if i%3==2 else 'closed')
                for i in range(9)]
            p.write_text('\n'.join(json.dumps(a) for a in rr)+'\n')
            run.main(['--corpus',str(p),'--out',str(q),'--freeze-out',str(f),'--tier','synthetic',
                      '--skip-transformer','--mc','8'])
            z=json.loads(q.read_text())
            self.assertEqual(z['freeze_sha256'],json.loads(f.read_text())['freeze_sha256'])
            self.assertFalse(z['economic_promotion'])


if __name__ == '__main__':
    unittest.main()
