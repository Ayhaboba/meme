import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import feed
from model_view import comparison_frame, fixture
from research.live_research_models.test_archive import ArchivedResearchModels
from research.live_research_models.test_demo import ArchiveChartTests


class ModelViewTests(unittest.TestCase):
    def test_preview_has_real_distinct_weights_without_advancing_accounts(self):
        monitor = feed.Monitor()
        a = fixture(monitor.agents)
        self.assertEqual(a, fixture(monitor.agents))
        self.assertTrue(a['preview_models'])
        self.assertEqual(a['focus'], a['comparison']['mint'])
        self.assertEqual(a['t'], a['comparison']['t'])
        models = a['comparison']['models']
        self.assertEqual(models['20']['lots'], [.5, .75, 1])
        self.assertEqual(models['100']['lots'], [2.5, 3.75, 5])
        self.assertEqual(models['20']['horizons'], models['100']['horizons'])
        self.assertEqual(len(models['20']['grid']), 45)
        self.assertNotEqual(models['20']['grid'], models['100']['grid'])
        self.assertTrue(all(not agent.book and not agent.windows for agent in monitor.agents.values()))
        self.assertIsNone(monitor.logpath)
        json.dumps(a, allow_nan=False)

    def test_live_requires_admitted_selected_token_and_retains_timestamp(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'CENTED_SESSION_DIR': tmp}):
            monitor = feed.Monitor('m1')
            tick = (100, 'buyer', True, .1, 38., 800_000_000.)
            monitor.advance(100, {}, chart_bucket={'m1':[tick]})
            snap = json.loads(feed.snapshot)
            self.assertIsNone(snap['comparison'])
            self.assertEqual(snap['trades'], 1)
            tick = (101, 'buyer', True, .1, 38., 800_000_000.)
            monitor.advance(101, {'m1':[tick]})
            frame = json.loads(feed.snapshot)['comparison']
            self.assertEqual((frame['mint'], frame['t']), ('m1',101))
            self.assertEqual(set(frame['models']), {'20','100'})
            monitor.advance(102,{})
            snap = json.loads(feed.snapshot)
            self.assertEqual(snap['t'],102)
            self.assertEqual(snap['comparison'],frame)
            self.assertTrue(Path(monitor.logpath).is_file())

    def test_mismatched_prefix_refuses_comparison(self):
        self.assertIsNone(comparison_frame('mint',100,{'20':{'features':[1]},'100':{'features':[2]}},{}))
