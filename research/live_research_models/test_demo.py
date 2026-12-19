from unittest import TestCase
from unittest.mock import patch
from pathlib import Path

from . import ResearchModels, load_chart


class ArchiveChartTests(TestCase):
    def test_pinned_chart_and_forecasts_share_one_identity(self):
        c = load_chart()
        identity = f"{c['mint']}:{c['decision']}"
        forecasts = ResearchModels.load().archive_example(c['feature_summary'],identity)
        self.assertEqual({row['example_id'] for row in forecasts.values()},{identity})
        self.assertLess(c['feature_end'],c['decision'])
        self.assertAlmostEqual(forecasts['ada_r2']['prediction'],.873217115689382)
        self.assertAlmostEqual(forecasts['ols']['prediction'],-3.220971196815708)

    def test_compact_chart_is_well_formed_and_does_not_invent_missing_candles(self):
        c = load_chart()
        series = c['series']
        ts = [row[0] for row in series]
        self.assertEqual(ts,sorted(set(ts)))
        self.assertEqual(c['bar5_count'], len({t//5 for t in ts if t<c['default_end']}))
        self.assertEqual(len(series),253)
        self.assertEqual(sum(r[-1] for r in series),375)
        self.assertEqual(sum(r[-1] for r in series if r[0]<c['default_end']),264)
        self.assertEqual(sum(r[-1] for r in series if c['feature_start']<=r[0]<=c['feature_end']),c['prefix'])
        self.assertGreater(max(t-s for s,t in zip(ts, ts[1:])),1)
        for t,close,op,high,low,volume,count in series:
            self.assertTrue(c['start']<=t<c['end'])
            self.assertTrue(0<low<=min(op,close)<=max(op,close)<=high)
            self.assertTrue(volume>0 and count>=1)

    def test_missing_fixture_has_no_fake_data(self):
        with patch('research.live_research_models.CHART_FILE',Path('/not-present/archive_chart.json')):
            self.assertIsNone(load_chart())
