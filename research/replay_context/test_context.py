import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from research.replay_context.__main__ import (
    CANDIDATE, case, describe, marks_from_lines, page, pin, seconds, select_mints,
)

CONTROL='7uCGB8bajniTAEuHuMDCRGwSMjmUroc9bJhiuitLpump'


def row(t,i,b=True,vol=1,price=2e-8,flag=False):
    return t,i,t%400,b,vol,price,flag


def action(t=15,policy='candidate',kind='unknown',**kw):
    d=dict(schema='meme.replay-event.v1',tier='archive_proxy',policy=policy,kind=kind,
           reason='',mint=CANDIDATE,source_clock='archive_event_s',time_s=t,
           value=None,unit=None,event_id=f'{t}/{kind}')
    d.update(kw)
    return json.dumps(d)


class ChartTests(unittest.TestCase):
    def test_ohlc_in_source_order_and_missing_seconds_preserved(self):
        bars=seconds([row(10.03,1,vol=3,price=3e-8),row(10.08,2,False,4,1e-8,True),
                      row(10.89,3,vol=.5,price=2e-8),row(13.01,4)])
        self.assertEqual(len(bars),2)
        self.assertEqual(bars[0],[10,30.,30.,10.,20.,3.5,4.,3,1])
        self.assertEqual(bars[1][0],13)

    def test_same_mint_keeps_unknown_and_uses_next_tick_as_context_only(self):
        e=marks_from_lines([action(15)])[CANDIDATE]
        a=case(CANDIDATE,'trial',[row(14.55,1),row(16.55,2)],0,e)
        self.assertEqual(a['markers'][0]['kind'],'unknown')
        self.assertIsNone(a['markers'][0]['v'])
        self.assertIn('00:00:16.550000',a['after']['15/unknown'])

    def test_mixed_clock_or_fabricated_missing_exit_are_rejected(self):
        for key,v in (('tier','synthetic'),('source_clock','synthetic_s'),('value',0),('time_s',15.01)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                marks_from_lines([action(**{key:v})])

    def test_fill_must_have_exact_tape_observation_in_same_second(self):
        e=marks_from_lines([action(15,kind='buy',value=2e-8,unit='SOL/token',
                                    effective_value=2.1e-8,effective_unit='SOL/token')])[CANDIDATE]
        with self.assertRaisesRegex(ValueError,'не сопоставилась'):
            case(CANDIDATE,'missing',[row(14.55,1),row(16.55,2)],0,e)
        a=case(CANDIDATE,'match',[row(15.55,1),row(16.55,2)],0,e)
        self.assertEqual(a['markers'][0]['eff'],21.)

    def test_market_coverage_before_pnl(self):
        rows_a=[row(10+i*6,j) for j,i in enumerate(range(70))]
        rows_b=[row(10+i*.3,j) for j,i in enumerate(range(80))]+[row(800,91)]
        markers={m:[dict(kind='sell',policy='random',eff=whocares)] for m,whocares in [(CONTROL,1.),(CANDIDATE,9999.)]}
        with patch('research.replay_context.__main__.observations',
                   side_effect=lambda _,m:(rows_a if m==CONTROL else rows_b, 0)):
            self.assertEqual([x[3] for x in select_mints(None,markers)],[CONTROL,CANDIDATE])

    def test_pinned_input_no_unapproved_substitution(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'another.parquet';p.write_bytes(b'unknown data')
            with self.assertRaisesRegex(ValueError,'не совпадает'):
                pin(p)

    def test_embedded_payload_cannot_close_reserved_script_tag(self):
        html=page({'test':'</script><img src=x>'})
        self.assertIn(r'\u003c/script>', html)
        self.assertNotIn('</script><img src=x>',html)
        self.assertNotIn('<!--INLINE_',html)


if __name__=='__main__':
    unittest.main()
