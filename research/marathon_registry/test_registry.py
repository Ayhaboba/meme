import json
from pathlib import Path
import tempfile
import unittest

from .registry import atomic_json, ingest, summarize


def event(**kw):
    return dict(author="rules", experiment_id="exp.1", family="impulse", mechanism_id="flow",
                kind="hypothesis", status="scored", timestamp="2026-12-19T05:30:00Z",
                source_sha="a"*64, priced_n=4, matched_strict=True, **kw)


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def put(self, name, rows, tail=""):
        path = self.root / name
        path.write_text("".join(json.dumps(r)+"\n" for r in rows) + tail)
        return path

    def test_torn_tail_and_resume_latest_no_double_count(self):
        old = event()
        old.update(status="planned", priced_n=0, matched_strict=False,
                   timestamp="2026-12-19T05:25:00Z")
        path = self.put("a", [old, event(), event()], '{"author":')
        rows, warnings = ingest([path, path])
        self.assertEqual(len(rows), 1)
        self.assertEqual(warnings, ["a"])
        self.assertEqual(summarize(rows)["hypotheses"]["priced_runs"], 1)
        self.put("a", [old, event(), event()], json.dumps(event()))
        self.assertEqual(ingest([path])[1], [])

    def test_distinct_mechanisms_variants_and_duplicate_fingerprint(self):
        rows = [event(prediction_sha="b"*64)]
        for idx in ("2", "3", "4"):
            other = event(prediction_sha="b"*64)
            other["experiment_id"] = "exp."+idx
            other.update(kind="parameter_variant", source_sha="a"*64 if idx != "4" else "c"*64)
            rows.append(other)
        records, _ = ingest([self.put("a", rows)])
        total = summarize(records)
        self.assertEqual(total["hypotheses"]["scored_mechanisms"], ["flow"])
        self.assertEqual(total["hypotheses"]["scored_parameter_variants"], 3)
        self.assertEqual(total["duplicate_groups"]["prediction_sha"][0]["runs"],
                         ["rules/exp.1", "rules/exp.2", "rules/exp.3"])

    def test_duplicate_revision_conflict_is_never_silently_counted(self):
        bad = event()
        bad.update(priced_n=5)
        with self.assertRaisesRegex(ValueError, "conflicting revisions"):
            ingest([self.put("a", [event(), bad])])

    def test_malformed_complete_line_and_bad_valid_json_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "malformed JSON"):
            ingest([self.put("a", [event()], "{\n")])
        with self.assertRaisesRegex(ValueError, "source_sha"):
            ingest([self.put("a", [event() | {"source_sha": "demo"}])])

    def test_fit_and_error_not_counts_as_scored(self):
        rows = []
        for i, status in enumerate(("fit", "error", "scored")):
            rows.append(event() | dict(experiment_id=f"m.{i}", status=status, kind="model",
                                       priced_n=0, matched_strict=False))
        total = summarize(ingest([self.put("a", rows)])[0])
        self.assertEqual(total["fit_or_scored_models_latest"], 2)
        self.assertEqual(total["models"]["scored_runs"], 1)
        self.assertEqual(total["models"]["priced_runs"], 0)

    def test_utc_instant_identity_and_no_booleans_to_counts(self):
        same = event()
        same["timestamp"] = "2026-12-19T00:30:00-05:00"
        self.assertEqual(len(ingest([self.put("a", [event(), same])])[0]), 1)
        with self.assertRaisesRegex(ValueError, "priced_n"):
            ingest([self.put("a", [event() | {"priced_n": True}])])

    def test_atomic_output_keeps_only_sanitized_aggregate(self):
        path = self.put("a", [event() | {"raw_orders": ["not persisted"]}])
        out = self.root / "current.json"
        atomic_json(out, summarize(ingest([path])[0]))
        self.assertNotIn("raw_orders", out.read_text())
        self.assertEqual(set(x.name for x in self.root.iterdir()), {"a", "current.json"})


if __name__ == "__main__":
    unittest.main()
