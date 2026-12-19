from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path
import unittest

from plan import plan

CONFIG = json.loads(Path(__file__).with_name("example-design.json").read_text())


def row(day, n=100, m=50, complete=True):
    return {"date": (date(2030, 1, 1) + timedelta(days=day)).isoformat(), "decisions": n,
            "matched": m, "matched_mints": min(8, m), "matched_time_blocks": min(12, m),
            "complete": complete}


class TestPlan(unittest.TestCase):
    def config(self):
        config = deepcopy(CONFIG)
        config["max_days"] = 180
        return config

    def test_many_attempts_on_one_day_are_not_many_days(self):
        answer = plan(self.config(), [row(7, 100000, 50000)])
        self.assertEqual(answer["usable_confirmation_days"], 1)
        self.assertEqual(answer["matched_confirmation_attempts"], 50000)
        self.assertNotEqual(answer["designation"], "TIMEBOX_COVERAGE_READY")

    def test_more_attrition_or_variance_requires_more_days(self):
        config = self.config()
        original = plan(config, [])["scenarios"]
        config["planning_match_rate"] = .1
        config["scenarios"][0]["between_day_sd"] = .1
        answer = plan(config, [])["scenarios"]
        self.assertGreater(answer[1]["matched_count_days"], original[1]["matched_count_days"])
        self.assertGreater(answer[0]["power_days"], original[0]["power_days"])

    def test_pilot_and_bad_coverage_do_not_count(self):
        answer = plan(self.config(), [row(0), row(7, m=5), row(8, complete=False),
                                     row(9, n=0, m=0), row(10)])
        self.assertEqual(answer["usable_confirmation_days"], 1)
        self.assertEqual(answer["matched_confirmation_attempts"], 50)

    def test_no_outcome_access_duplicate_or_impossible_counts(self):
        for rows in ([dict(row(7), pnl=20)], [row(8), row(8)], [row(8, m=101)]):
            with self.assertRaises(ValueError):
                plan(self.config(), rows)

    def test_final_stop_and_planning_redesign(self):
        self.assertEqual(plan(CONFIG, [])["designation"], "REDESIGN_BEFORE_OPENING_OUTCOMES")
        self.assertEqual(plan(CONFIG, [row(i, m=5) for i in range(28)])["designation"],
                         "TIMEBOX_INSUFFICIENT")

    def test_coverage_ready_is_not_statistical_admission(self):
        cfg = self.config()
        answer = plan(cfg, [row(i) for i in range(180)])
        self.assertEqual(answer["designation"], "TIMEBOX_COVERAGE_READY")
        self.assertIn("NOT_SIGNIFICANCE_OR_ADMISSION", answer["dispatch"])
