from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import math
from . import ResearchModels


class ArchivedResearchModels(TestCase):
    def test_numeric_models_load_and_predict_on_common_frozen_features(self):
        models=ResearchModels.load()
        self.assertIsNotNone(models.artifact)
        replay=models.archive_example()
        ada,ols=replay['ada_r2'],replay['ols']
        self.assertEqual(ada['example_id'],ols['example_id'])
        self.assertEqual({ada['state'],ols['state']},{'ok'})
        self.assertEqual({ada['scope'],ols['scope']},{'archive_replay'})
        self.assertEqual((ada['lot_usd'],ols['lot_usd']),(.75,37.5))
        self.assertLessEqual(0,ada['prediction'])
        self.assertLessEqual(ada['prediction'],1)
        self.assertTrue(math.isfinite(ols['prediction']))
        self.assertTrue(math.isfinite(ols['joint_stress_usd']))
        self.assertEqual(replay,models.archive_example())
        self.assertEqual(ada['horizon_s'],5)

    def test_live_cannot_mix_available_archival_models_and_incomplete_rows(self):
        for row in ResearchModels.load().evaluate(rows=[object()],t=100).values():
            self.assertEqual(row['state'],'unsupported')
            self.assertEqual(row['artifact_status'],'verified')
            self.assertIn('порядка',row['reason'])
            self.assertNotIn('prediction',row)

    def test_missing_artifact_fails_closed(self):
        with patch('research.live_research_models.MODEL_FILE',Path('/not-present/archive.json')):
            models=ResearchModels.load()
        for row in models.archive_example().values():
            self.assertEqual(row['state'],'unsupported')
            self.assertNotIn('prediction',row)
        self.assertEqual(models.evaluate()['ols']['artifact_status'],'unavailable')
