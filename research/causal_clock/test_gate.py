import json
import subprocess
import sys
import unittest

from research.causal_clock.gate import RunClock, stage_at


def m(ns, domain="a"*32):
    return [domain, ns]


WS = dict(origin="live_ws", path="inline", block_time=0, received=m(10), decoded=m(30),
          proof_ready=m(40), quote_id="state-A:revision-1", verified_for="state-A:revision-1")


class ClockTests(unittest.TestCase):
    def test_receipt_and_event_are_not_decision_time(self):
        # Both deliberately invalid baselines accept the same fixture.
        self.assertLess(WS["block_time"], 20)
        self.assertLess(WS["received"][1], 20)
        self.assertEqual(stage_at(WS, m(20)), "received")
        self.assertEqual(stage_at(WS, m(39)), "decoded")
        self.assertEqual(stage_at(WS, m(41)), "quote_ready")

    def test_no_order_proof_for_same_tick(self):
        for t, stage in [(10, "unavailable"), (30, "received"), (40, "decoded")]:
            self.assertEqual(stage_at(WS, m(t)), stage)
        self.assertEqual(stage_at(dict(WS, proof_ready=m(30)), m(41)), "decoded")

    def test_run_restart_or_utc_not_comparable(self):
        self.assertEqual(stage_at(WS, m(100, "b"*32)), "unavailable")
        for stage in ("received", "decoded", "proof_ready"):
            with self.subTest(stage=stage):
                self.assertNotEqual(stage_at({**WS, stage: m(15, "UTC")}, m(41)), "quote_ready")

    def test_late_fields_and_historical_repairs_do_not_revise_the_prefix(self):
        prefix = dict(WS, decoded=None, proof_ready=None, verified_for=None)
        for t in (9, 10, 11, 20, 29, 30):
            self.assertEqual(stage_at(prefix, m(t)), stage_at(WS, m(t)))
        for block in (None, -10**30, 10**30):
            self.assertEqual(stage_at(dict(WS, block_time=block), m(35)), "decoded")
        history = dict(WS, origin="http_history", received=m(11), decoded=m(12), proof_ready=m(14))
        self.assertEqual(stage_at(history, m(20)), "unavailable")

    def test_independent_live_http_is_not_archive_or_ws(self):
        live = dict(WS, origin="live_http", received=m(11), decoded=m(12), proof_ready=m(14))
        self.assertEqual(stage_at(live, m(20)), "quote_ready")
        self.assertEqual(stage_at(WS, m(20)), "received")
        self.assertEqual(stage_at(dict(live, proof_ready=m(50)), m(20)), "decoded")

    def test_missing_inverted_malformed_or_wrong_quote_evidence(self):
        for mark in (None, [], ["", 7], ["  ", 7], m(True), m(-3), m(1.0), m(41)):
            self.assertNotEqual(stage_at(dict(WS, decoded=mark), m(45)), "quote_ready")
        for overrides in (dict(verified_for=None), dict(verified_for="state-B:revision-1"),
                          dict(quote_id=" ", verified_for=" "), dict(origin="unknown")):
            self.assertNotEqual(stage_at(dict(WS, **overrides), m(45)), "quote_ready")
        for bad in (None, {}, m(True)):
            self.assertEqual(stage_at(WS, bad), "unavailable")

    def test_proof_worker_finished_but_policy_has_not_seen_it(self):
        queued = dict(WS, path="queued", published=m(55))
        for t in (41, 54, 55):
            self.assertEqual(stage_at(queued, m(t)), "verified_not_published")
        self.assertEqual(stage_at(queued, m(56)), "quote_ready")
        for extra in (dict(path=None), dict(path="queued", published=m(38)),
                      dict(path="queued", published=m(45, "b"*32))):
            self.assertEqual(stage_at(dict(WS, **extra), m(60)), "verified_not_published")

    def test_recorder_generates_distinct_clock_domains_and_rejects_wall_label(self):
        a, b = RunClock(), RunClock()
        x, y = a.stamp(), a.stamp()
        self.assertEqual(x[0], y[0])
        self.assertLessEqual(x[1], y[1])
        self.assertNotEqual(a.run_id, b.run_id)
        utc = dict(WS, received=m(1, "UTC"), decoded=m(2, "UTC"), proof_ready=m(3, "UTC"))
        self.assertEqual(stage_at(utc, m(5, "UTC")), "unavailable")

    def test_jsonl_entrypoint(self):
        rows = [dict(WS, decision=m(20)), dict(WS, decision=m(41)), None]
        inp = "".join(json.dumps(row)+"\n" for row in rows) + "not-json\n"
        run = subprocess.run([sys.executable, "-B", "-m", "research.causal_clock.gate"],
                             input=inp, capture_output=True, text=True, check=True)
        self.assertEqual([json.loads(r)["available"] for r in run.stdout.splitlines()],
                         [False, True, False, False])


if __name__ == "__main__":
    unittest.main()
