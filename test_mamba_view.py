import base64
import struct
import unittest

import feed
from mamba_view import LiveVolatility, archive_volatility
from research.cryptomamba_ssm.test_forecast import ForecastTest


def bar(t,p=1):
    return [t,p,p,p,p,1.,1]


class Predictor:
    def __init__(self):
        self.calls=[]
    def evaluate(self,t,rows):
        self.calls.append((t,list(rows)))
        return {'state':'ok','asof':t,'volatility_pct':2.0,'observed_bins':len(rows),'window_s':32}


def logs(quote=None):
    raw=feed.TAG+struct.pack('<32sQQ?32sqQQ',bytes([2])*32,10**9,10**6,True,bytes([3])*32,100,10**9,10**6)
    if quote is not None:
        raw+=bytes(258-len(raw))+struct.pack('<I',0)+bytes(1+32)+struct.pack('<I',0)+quote
    return [f'Program {feed.PROGRAM} invoke [1]','Program data: '+base64.b64encode(raw).decode(),f'Program {feed.PROGRAM} success']


class Integration(unittest.TestCase):
    def test_selected_stream_runs_same_prefix_as_batch(self):
        p=Predictor()
        s=LiveVolatility('chosen-mint',p)
        s.reset(connected_at=100)
        seen=[]
        for t in range(100,136):
            b=bar(t) if t%2 else None
            if b and t>100:seen.append(b)
            frame=s.step(t,b,online=True,now=t+1.01)
            self.assertEqual(frame['state'],'warmup' if t<132 else 'ok')
        self.assertEqual(p.calls[-1],(135,[row for row in seen if row[0]>103]))

    def test_disconnect_wrong_venue_and_missing_clock_close_gate(self):
        p=Predictor()
        s=LiveVolatility('chosen-mint',p)
        s.reset(connected_at=100)
        for t in range(101,133):
            s.step(t,bar(t),online=True,now=t+1)
        self.assertEqual(s.step(133,bar(133),online=True,now=135.999)['state'],'ok')
        self.assertEqual(s.step(134,bar(134),online=True,now=137)['state'],'stale')
        self.assertEqual(s.step(135,bar(135),online=False)['state'],'stale')
        self.assertEqual(s.step(136,bar(136),online=True)['state'],'stale')
        s.reset(connected_at=136)
        s.step(137,bar(137),online=True)
        self.assertEqual(s.step(138,bar(138),online=True,valid_venue=False)['state'],'unavailable')
        self.assertEqual(s.step(139,bar(139),online=True)['elapsed_s'],1)
        self.assertEqual(len(p.calls),2)

    def test_clock_jump_discards_all_prejump_data(self):
        p=Predictor()
        s=LiveVolatility('chosen-mint',p)
        s.reset(connected_at=100)
        s.step(101,bar(101),online=True)
        self.assertEqual(s.step(103,bar(103),online=True)['state'],'warmup')
        self.assertEqual(s.step(104,bar(104),online=True)['observed_bins'],1)

    def test_archive_uses_first_closed_prefix_not_post_decision_candles(self):
        chart=dict(mint='source-mint',start=10,default_end=120,series=[bar(t,2*t) for t in range(10,110)])
        p=Predictor()
        out=archive_volatility(chart,p)
        self.assertEqual(out['mint'],'source-mint')
        self.assertEqual(p.calls,[(41,chart['series'][:32])])
        chart['series'][45]=bar(55,9999)
        self.assertEqual(archive_volatility(chart,Predictor()),out)

    def test_trained_streaming_snapshot_equals_archive_and_batch(self):
        from research.cryptomamba_ssm import Forecast
        from research.live_research_models import load_chart
        chart=load_chart()
        m=Forecast.load()
        a=archive_volatility(chart,m)
        self.assertEqual(a['state'],'ok')
        t=a['asof']
        s=LiveVolatility(chart['mint'],m)
        s.reset(connected_at=chart['start']-1)
        bars={row[0]:row for row in chart['series']}
        for tick in range(chart['start'],t+1):
            live=s.step(tick,bars.get(tick),online=True,now=tick+1.)
        self.assertEqual(live,m.evaluate(t,chart['series']))
        self.assertEqual(live,{k:v for k,v in a.items() if k!='mint'})

    def test_native_shadow_filter_does_not_change_chart_legacy_behavior(self):
        cases=[(None,1,0),(bytes(32),1,1),(bytes([7])*32,0,0)]
        for quote,expected,expected_native in cases:
            native=[]
            n=list(feed.trades(logs(quote),100,native_rows=native))
            self.assertEqual(len(n),expected)
            self.assertEqual(len(native),expected_native)


if __name__=='__main__':
    unittest.main()
