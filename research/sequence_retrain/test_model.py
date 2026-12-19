"""Unit and CPU integration tests for the research Transformer."""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from research.sequence_retrain import model


def sample(time, *, exit_available=True, ret=0.01, ready=None, seq_len=2, marker=1.0):
    return model.SequenceExample(
        steps=tuple((marker + i, -0.5 * i) for i in range(seq_len)),
        step_times=tuple(range(time - seq_len, time)),
        decision_time=time,
        net_return=ret if exit_available is True else None,
        exit_available=exit_available,
        label_ready_time=(time + 2 if ready is None else ready) if exit_available is not None else None,
    )


class SchemaTests(unittest.TestCase):
    def test_refuse_future_or_tied_feature(self):
        for ts in ((10,), (11,)):
            with self.assertRaisesRegex(ValueError, "strictly known"):
                model.SequenceExample(((1.0,),), ts, 10)

    def test_refuse_bad_clock_and_nonfinite_data(self):
        for ts in ((False,), (-1,), (1.0,)):
            with self.assertRaises(ValueError):
                model.SequenceExample(((1.0,),), ts, 10)
        for value in (float("nan"), float("inf"), True):
            with self.assertRaisesRegex(ValueError, "finite"):
                model.SequenceExample(((value,),), (1,), 10)
        with self.assertRaisesRegex(ValueError, "chronological"):
            model.SequenceExample(((1.0,), (2.0,)), (9, 8), 10)

    def test_require_observed_price_and_causal_label_ready_time(self):
        base = (((1.0,),), (9,), 10)
        with self.assertRaisesRegex(ValueError, "executable exit"):
            model.SequenceExample(*base, 0.1, False, 12)
        with self.assertRaisesRegex(ValueError, "strictly after"):
            model.SequenceExample(*base, 0.1, True, 10)
        with self.assertRaisesRegex(ValueError, "carry a label_ready_time"):
            model.SequenceExample(*base, 0.1, True)
        with self.assertRaisesRegex(ValueError, "must not"):
            model.SequenceExample(*base, None, None, 12)


@unittest.skipUnless(model.torch is not None, "optional PyTorch missing")
class TorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._threads = model.torch.get_num_threads()
        model.torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        model.torch.set_num_threads(cls._threads)

    def setUp(self):
        self.rows = [sample(10), sample(20, ret=-.03, seq_len=4), sample(30, exit_available=False)]

    def fit(self, examples=None, **kw):
        return model.fit_transformer(
            examples if examples is not None else self.rows, 100, epochs=2, batch_size=2, max_steps=8, **kw,
        )

    def test_two_heads_and_variable_length(self):
        c = self.fit()
        rows = [sample(101, seq_len=1), sample(110, seq_len=10), sample(130, seq_len=2)]
        many = c.predict(rows)
        one = c.predict(rows, batch_size=1)
        self.assertEqual(len(many), 3)
        for a, b in zip(many, one):
            self.assertTrue(math.isfinite(a.expected_net_return))
            self.assertTrue(0 < a.exit_probability < 1)
            self.assertAlmostEqual(a.expected_net_return, b.expected_net_return, places=6)
            self.assertAlmostEqual(a.exit_probability, b.exit_probability, places=6)
        self.assertEqual(c.predict([]), [])
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            c.predict([model.SequenceExample(((1.0,),), (1,), 10)])

    def test_purge_late_same_clock_and_censored_before_scaling(self):
        extra = [
            sample(40, marker=1e6, ret=1e6, ready=101),
            sample(50, marker=1e6, ret=1e6, ready=100),
            sample(100, marker=1e6, ret=1e6),
            sample(80, marker=1e6, exit_available=None),
        ]
        base = self.fit()
        polluted = self.fit(self.rows + extra)
        self.assertEqual(base.feature_scaler, polluted.feature_scaler)
        self.assertEqual(base.predict([sample(140)]), polluted.predict([sample(140)]))
        self.assertEqual(polluted.audit.mature_examples, 3)
        self.assertEqual(polluted.audit.priced_examples, 2)
        self.assertEqual(polluted.audit.observed_no_exit_examples, 1)
        self.assertEqual(polluted.audit.not_mature_at_cutoff, 2)
        self.assertEqual(polluted.audit.at_or_after_cutoff, 1)
        self.assertEqual(polluted.audit.censored_examples, 1)

    def test_refuse_incomplete_two_head_fit_and_mark_diagnostic(self):
        with self.assertRaisesRegex(ValueError, "both observed classes"):
            self.fit(self.rows[:2])
        with self.assertRaisesRegex(ValueError, "no priced labels"):
            self.fit(self.rows[2:])
        diag = self.fit(self.rows[:2], diagnostic_priced_only=True)
        self.assertIsNone(diag.predict([sample(130)])[0].exit_probability)

    def test_causal_mask_protects_prefix(self):
        torch = model.torch
        c = self.fit()
        x = torch.linspace(-1, 1, 12).reshape(1, 4, 3)
        altered = x.clone()
        altered[:, 2:] += 100
        lengths = torch.tensor([4])
        with torch.inference_mode():
            a = c.model.forward_tokens(x, lengths)
            b = c.model.forward_tokens(altered, lengths)
        torch.testing.assert_close(a[:, :2], b[:, :2], atol=1e-6, rtol=0)
        self.assertFalse(torch.allclose(a[:, 2:], b[:, 2:]))

    def test_candidate_exact_cpu_roundtrip_and_refuse_overwrite(self):
        c = self.fit()
        rows = [sample(120)]
        prediction = c.predict(rows)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td, "candidate.pt")
            c.save(p)
            self.assertEqual(model.TransformerCandidate.load(p).predict(rows), prediction)
            with self.assertRaises(FileExistsError):
                c.save(p)
            self.assertEqual(model.TransformerCandidate.load(p).predict(rows), prediction)

    def test_seed_does_not_change_callers_cpu_rng(self):
        state = model.torch.random.get_rng_state().clone()
        c1 = self.fit(seed=1234)
        c2 = self.fit(seed=1234)
        self.assertTrue(model.torch.equal(state, model.torch.random.get_rng_state()))
        self.assertEqual(c1.predict([sample(120)]), c2.predict([sample(120)]))

    def test_inference_does_not_read_labels(self):
        c = self.fit()
        first = sample(120, ret=0.01)
        second = sample(120, ret=None, exit_available=None)
        self.assertEqual(c.predict([first]), c.predict([second]))


if __name__ == "__main__":
    unittest.main()
