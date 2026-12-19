"""Contract tests run with NumPy only; archive training/parity is a separate command."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from . import ARTIFACT, Forecast, WINDOW, window


def candles():
    return [[s,1.0,1.0,1.005**s*1.03,1.005**s,.5+(s%3)*.03,3] for s in range(WINDOW)]


class ForecastTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model=Forecast.load()

    def test_cpu_healthy(self):
        p=self.model.evaluate(WINDOW-1,candles())
        self.assertEqual(p['state'],'ok')
        self.assertEqual(p['observed_bins'],WINDOW)
        self.assertEqual(p['horizon_s'],5)
        self.assertEqual(p['volatility_pct'],p['horizons']['5'])
        self.assertTrue(all(0 <= v < 1000 for v in p['horizons'].values()))

    def test_future_cannot_influence_output(self):
        t=WINDOW-1
        self.assertEqual(self.model.evaluate(t,candles()),self.model.evaluate(t,candles()+[[t+1,1,1,1000,1,95]]))

    def test_missing_and_stale(self):
        self.assertEqual(self.model.evaluate(WINDOW-1,candles()[:5])['state'],'warmup')
        self.assertEqual(self.model.evaluate(WINDOW+4,candles())['state'],'stale')
        self.assertNotIn('volatility_pct',self.model.evaluate(WINDOW+4,candles()))
        self.assertEqual(self.model.evaluate(WINDOW-1,candles()+[candles()[-1]])['state'],'unavailable')

    def test_order_and_price_units_do_not_change_inputs(self):
        original=candles()
        transformed=[[t,12.,33.,1e6*hi,1e6*lo,v,count] for t,c,o,hi,lo,v,count in reversed(original)]
        x,*_=window(WINDOW-1,original)
        xu,*_=window(WINDOW-1,transformed)
        np.testing.assert_array_equal(x,xu)

    def test_refuses_shape_tampering(self):
        x=json.loads(ARTIFACT.read_text())
        x['weights']['output_b']=[-99]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'shape.json'
            p.write_text(json.dumps(x))
            with self.assertRaises(ValueError):
                Forecast.load(p)


if __name__=='__main__':
    unittest.main()
