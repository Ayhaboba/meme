import base64
import struct
import unittest

from launch_scan import LaunchScan, PUMP, TOKEN_PROGRAMS, CREATE_TAG, TRADE_TAG, _encode, scored_swap
from research.sol_provenance.prove_quote import b58

AUTH = _encode(b"\x09" * 32)
MINT = _encode(b"\x06" * 32)
OTHER = _encode(b"\x0a" * 32)
FAKE = "11111111111111111111111111111111"


def create(t=101, mint=6, quote=bytes(32), prefix=PUMP, trim=0):
    raw = (CREATE_TAG + b"\0"*12 + bytes([mint])*32 + b"\x02"*32 + b"\x03"*32 +
           b"\x09"*32 + struct.pack("<q4Q", t, 1, 2, 3, 4) + b58(sorted(TOKEN_PROGRAMS)[0])
           + bytes(2) + quote + bytes(18))
    if trim:
        raw = raw[:-trim]
    return [f"Program {prefix} invoke [1]", "Program data: " + base64.b64encode(raw).decode(),
            f"Program {prefix} success"]


def trade(t, mint=MINT, side=True, amount=1):
    return mint, (t, AUTH, side, amount, 5, 6)

def swap_wire(t, *, side=1, amount=1_000_000_000, quote_amount=None, native=True):
    fixed = (TRADE_TAG + struct.pack("<32sQQB32sq", b"\x06"*32, amount, 20, side, b"\x09"*32,t))
    name = b"buy_v2" if side else b"sell_v3"
    return (fixed.ljust(258, b"\0") + struct.pack("<I", len(name)) + name +
            bytes(33+4) + (bytes(32) if native else b"\xff"*32) +
            struct.pack("<Q", amount if quote_amount is None else quote_amount) + bytes(56))


def event_logs(raw):
    return [f"Program {PUMP} invoke [1]", "Program data: "+base64.b64encode(raw).decode(),
            f"Program {PUMP} success"]


class ResearchScorer:
    def __init__(self):
        self.calls=[]
    def score_window(self, rows, birth, **opts):
        self.calls.append((list(rows),birth,opts))
        return dict(status="provisional" if opts["complete"] and opts["feature_valid"] else "insufficient_data",
                    raw_score=.7 if opts["complete"] and opts["feature_valid"] else None,
                    calibrated_prob=None, model_version="fake-test", features={})


class ScanTest(unittest.TestCase):
    def setUp(self):
        self.scan = LaunchScan()
        self.scan.connect(100)

    def test_not_a_launch_from_trade_unauthorized_or_legacy_create(self):
        bad = [create(t=98), create(quote=b"\xff"*32), create(prefix=FAKE), create(trim=1),
               create()+["Log truncated"]]
        for j, logs in enumerate(bad):
            self.scan.packet(str(j), j, 101, logs, native_rows=[trade(101)])
        self.scan.packet("failed", 6, 101, create(), successful=False, native_rows=[trade(101)])
        self.scan.packet("trade", 7, 101, [], native_rows=[trade(101)])
        self.assertEqual(self.scan.snapshot(101)["rows"], [])

    def test_only_tracked_token_window_and_dedup(self):
        self.scan.packet("birth", 20, 101, create(), native_rows=[trade(101), trade(101,OTHER)])
        self.scan.packet("second", 21, 102, [], native_rows=[trade(102,side=False,amount=3)])
        self.scan.packet("second", 21, 102, [], native_rows=[trade(102,side=False,amount=5)])
        for tick in range(101, 160):
            self.scan.snapshot(tick)
        self.scan.packet("last", 22, 160, [], native_rows=[trade(160)])
        self.scan.snapshot(160)
        self.scan.packet("too late", 23, 161, [], native_rows=[trade(161)])
        row, = self.scan.snapshot(161)["rows"]
        self.assertEqual((row["mint"],row["buys"],row["sells"],row["volume_sol"]),(MINT,2,1,5))
        self.assertEqual(row["state"], "ready")
        self.assertEqual(row["detail"]["signals"][0]["value"], 1)
        self.assertIsNone(row["score"])

    def test_capture_time_separate_and_gap_censors(self):
        self.scan.packet("birth",20,103,create(t=101),native_rows=[trade(103)])
        row, = self.scan.snapshot(103)["rows"]
        self.assertEqual((row["launch_time"], row["started_at"]), (101,103))
        self.scan.disconnect()
        self.scan.connect(105)
        self.scan.packet("post",21,106,[],native_rows=[trade(106,amount=9)])
        row, = self.scan.snapshot(106)["rows"]
        self.assertEqual((row["state"],row["volume_sol"]), ("incomplete",1))

    def test_gap_between_settled_seconds_marks_incomplete(self):
        self.scan.packet("birth", 20, 101, create())
        self.scan.snapshot(101)
        row, = self.scan.snapshot(103)["rows"]
        self.assertEqual(row["state"],"incomplete")
        self.assertIsNone(row["volume_sol"])

    def test_capacity_ttl_and_trade_cap(self):
        scan = LaunchScan(capacity=1, ttl_s=60, per_mint_limit=1)
        scan.connect(100)
        scan.packet("a",20,101,create(),native_rows=[trade(101),trade(101)])
        scan.packet("b",21,102,create(t=102,mint=10))
        view=scan.snapshot(102)
        self.assertEqual(view["ignored_capacity"],1)
        self.assertEqual(view["rows"][0]["state"],"incomplete")
        self.assertEqual(view["rows"][0]["volume_sol"],1)
        self.assertEqual(scan.snapshot(161)["rows"],[])
        self.assertEqual(scan.snapshot(161)["expired"],1)

    def test_exact_quote_and_chain_clock(self):
        self.assertEqual(scored_swap(swap_wire(101), 102),(101,-1))
        self.assertEqual(scored_swap(swap_wire(101,side=0),102),(101,1))
        for bad in (swap_wire(101,native=False), swap_wire(101,quote_amount=0),
                    swap_wire(101)[:-1], swap_wire(101, side=2), swap_wire(103), swap_wire(97)):
            self.assertIsNone(scored_swap(bad,102))

    def test_provisional_score_targets_one_observed_creation_and_records_once(self):
        scorer=ResearchScorer()
        journal=[]
        scan=LaunchScan(target=MINT,scorer=scorer,record=journal.append)
        scan.connect(100)
        scan.packet("other",20,101,create(mint=10))
        scan.packet("birth",20,101,create())
        scan.packet("swap",21,102,event_logs(swap_wire(101)))
        scan.packet("swap",21,102,event_logs(swap_wire(101)))
        self.assertIsNone(scan.snapshot(101)["rows"][0]["score"])
        for t in range(102,161):
            final=scan.snapshot(t)
        row, = final["rows"]
        self.assertEqual((row["mint"],row["score"],row["calibrated_prob"]), (MINT,.7,None))
        self.assertEqual(scorer.calls, [([(101,-1)],101,dict(elapsed_s=60,complete=True,feature_valid=True))])
        self.assertIsNone(journal[0]["missing_events"])
        self.assertEqual(journal[0]["window_seconds"], 60)
        scan.snapshot(161)
        self.assertEqual(len(journal),1)

    def test_uncertain_quote_does_not_get_a_score(self):
        scorer=ResearchScorer()
        scan=LaunchScan(scorer=scorer)
        scan.connect(100)
        scan.packet("birth",20,101,create())
        scan.packet("bad",21,102,event_logs(swap_wire(101,quote_amount=0)))
        for t in range(101,161):
            frame=scan.snapshot(t)
        self.assertIsNone(frame["rows"][0]["score"])
        self.assertFalse(scorer.calls[0][2]["feature_valid"])

    def test_unattributed_packet_does_not_invalidate_every_mint(self):
        scorer=ResearchScorer()
        scan=LaunchScan(scorer=scorer)
        scan.connect(100)
        scan.packet("birth",20,101,create())
        scan.packet("unknown",21,102,["Log truncated"])
        self.assertEqual(scan.snapshot(101)["unattributed_invalid_notices"],1)
        self.assertTrue(scan.entries[MINT].feature_valid)
        scan.packet("known",22,103,event_logs(swap_wire(103)[:40])[:-1]+["Log truncated"])
        self.assertFalse(scan.entries[MINT].feature_valid)


if __name__=="__main__":
    unittest.main()
