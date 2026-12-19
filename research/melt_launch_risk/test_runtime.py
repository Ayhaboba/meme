import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import runtime as m


def document():
    # A model-shaped oracle for unit tests only; no trained data are tracked.
    d=dict(schema=m.SCHEMA,model_version=m.VERSION,feature_names=list(m.FEATURE_NAMES),
           intercept=0.25,trees=[[[0,2.0,1,2],[-0.1],[0.2]]]+[[[0.0]]]*99,
           license='CC-BY-NC-4.0',calibrated_logit=None)
    return dict(d,payload_sha256=hashlib.sha256(m._canonical(d)).hexdigest())


class MeltRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.runner=m.MeltRuntime.from_artifact(document())
        self.rows=[(100,-2.0),(101,+0.8),(110,-1.0),(146,-5.0)]

    def test_strict_half_open_prefix_and_permutation(self):
        baseline=m.features_from_rows(self.rows, 100)
        self.assertEqual(baseline,m.features_from_rows([(160,9876),*reversed(self.rows),(99,999)],100))
        self.assertAlmostEqual(baseline[3],.75)
        self.assertAlmostEqual(baseline[4],7.2/8.8)

    def test_completed_score_matches_known_tree(self):
        p=self.runner.score_window(self.rows,100,elapsed_s=60,complete=True)
        self.assertEqual(p['status'],'provisional')
        self.assertEqual(p['applicability'],'provisional / conditional-on-migration cohort')
        self.assertAlmostEqual(p['raw_score'],m._sigmoid(.45))
        self.assertIsNone(p['calibrated_prob'])

    def test_warmup_and_interrupted_window(self):
        self.assertEqual(self.runner.score_window(self.rows,100,elapsed_s=59,complete=True)['status'],'warming_up')
        p=self.runner.score_window(self.rows,100,elapsed_s=60,complete=False)
        self.assertEqual(p['status'],'insufficient_data')
        self.assertIsNone(p['raw_score'])

    def test_no_birth_no_finite_features_no_complete_coverage(self):
        for rows,birth,complete in [(self.rows,None,True),([],100,True),([(100,float('nan'))],100,True),(self.rows,100,None)]:
            p=self.runner.score_window(rows,birth,elapsed_s=60,complete=complete)
            self.assertEqual(p['status'],'insufficient_data')
            self.assertIsNone(p['raw_score'])

    def test_requires_native_validated_features_and_local_model(self):
        invalid=self.runner.score_window(self.rows,100,elapsed_s=60,complete=True,feature_valid=False)
        self.assertEqual(invalid['reason'],'unsupported_or_interrupted_prefix')
        missing=m.MeltRuntime().score_window(self.rows,100,elapsed_s=60,complete=True)
        self.assertEqual(missing['reason'],'local_model_missing')
        self.assertIsNone(missing['raw_score'])

    def test_corrupt_json_and_wrong_schema_disallowed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.json'
            p.write_text(json.dumps(document()))
            self.assertIsNotNone(m.MeltRuntime.load(p).model)
            doc=document()
            doc['trees'][0][0][2]=0
            self.assertRaises(ValueError,m.MeltRuntime.from_artifact,doc)
            checksum=doc.pop('payload_sha256')
            doc=dict(doc,payload_sha256=hashlib.sha256(m._canonical(doc)).hexdigest())
            self.assertNotEqual(doc['payload_sha256'],checksum)
            self.assertRaises(ValueError,m.MeltRuntime.from_artifact,doc)

    def test_module_path_default_and_override(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.json'
            p.write_text(json.dumps(document()))
            with patch.dict('os.environ',{'MEME_MELT_ARTIFACT':str(p)}):
                self.assertIsNotNone(m.MeltRuntime.load().model)
