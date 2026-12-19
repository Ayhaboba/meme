import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import audit


def row(sig, timestamp, slot, failed=False):
    return dict(signature=sig, blockTime=timestamp, slot=slot, err={} if failed else None)


class AuditTest(unittest.TestCase):
    def config(self, path, **changes):
        kwargs = dict(mint="m", rpc="https://example.com", start=100, end=110,
                      page_size=3, max_pages=1, retries=0, state=path)
        kwargs.update(changes)
        return SimpleNamespace(**kwargs)

    def test_resume_and_half_open_interval(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.config(Path(d) / "checkpoint.json")
            a = audit.index(lambda *_: ([row("outside", 110, 22), row("new", 109, 21)], "ok"), config)
            self.assertFalse(a["crossed"])
            def resumed(n, p):
                self.assertEqual(p[1]["before"], "new")
                return [row("new", 109, 21), row("start", 100, 19), row("prior", 99, 18)], "ok"
            b = audit.index(resumed, config)
            self.assertTrue(b["crossed"])
            self.assertEqual(set(b["rows"]), {"new", "start"})
            self.assertTrue(audit.summary(b, {"start"}, set(), False)["index_time_boundaries_reached"])

    def test_mismatch_and_uncertainty(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.config(Path(d) / "checkpoint.json")
            a = audit.index(lambda *_: ([row("x", None, 10)], "ok"), config)
            self.assertFalse(audit.summary(a, set(), set(), False)["index_time_boundaries_reached"])
            self.assertIsNone(audit.summary(a, set(), set(), False)["indexed_success_in_raw_receipts"])
            with self.assertRaises(ValueError):
                audit.index(lambda *_: self.fail(), self.config(config.state, end=111))

    def test_failed_rows_are_not_successes(self):
        with tempfile.TemporaryDirectory() as d:
            config = self.config(Path(d) / "checkpoint.json")
            a = audit.index(lambda *_: ([row("x", 105, 10, True)], "ok"), config)
            s = audit.summary(a, set(), {"x"}, True)
            self.assertEqual((s["address_index_success_count"], s["address_index_total_count"]), (0, 1))

    def test_gate_respects_mint_window_and_omissions(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "clock.jsonl"
            clock = dict(observed=2, admitted=0, details_omitted=1, rejected={"rpc_failure": 2},
                         quotes=[dict(mint="m", signature="a"), dict(mint="z", signature="wrong")])
            path.write_text(json.dumps(dict(t=10, curve_clock=clock)) + "\n")
            self.assertEqual(audit.seen_candidates(path, "m", 10, 11),
                             ({"a"}, dict(observed=2, admitted=0, details_omitted=1),
                              dict(rpc_failure=2)))

if __name__ == "__main__":
    unittest.main()
