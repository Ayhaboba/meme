import base64
import json
from pathlib import Path
import struct
import unittest

import launch_risk as lr


MINT = lr._encode(bytes([6])*32)
CREATOR = lr._encode(bytes([7])*32)
OTHER = lr._encode(bytes([8])*32)
BUY_B = lr._encode(bytes([9])*32)


def create_logs(mint_raw=bytes([6])*32, ts=101, suffix=True, quote=bytes(32)):
    raw=(lr.CREATE_TAG + b"\0"*12 + mint_raw + bytes([1])*64 + bytes([7])*32 +
         struct.pack("<q4Q", ts, 1, 2, 3, 4)+bytes(32)+bytes(2)+quote)
    if suffix:
        raw += bytes(18)
    return [f"Program {lr.PUMP} invoke [1]", "Program data: "+base64.b64encode(raw).decode(),
            f"Program {lr.PUMP} success"]


def row(t, actor, buy, amount=1., mint=MINT):
    return mint, (t, actor, buy, amount, 8, 40)


def signals(frame):
    return {entry["id"]:entry for entry in frame["signals"]}


class Risk(unittest.TestCase):
    def setUp(self):
        self.risk=lr.LaunchRisk(MINT)
        self.risk.reset(connected_at=100)

    def test_create_and_creator_role(self):
        self.risk.ingest(101,"create",10,[],create_logs())
        self.risk.ingest(102,"buy",11,[row(102,CREATOR,True)],[])
        self.risk.ingest(103,"sell",12,[row(103,CREATOR,False,3)],[])
        view=self.risk.snapshot(103,online=True)
        self.assertEqual((view["window_kind"],view["window_start"],view["totals"]["volume_sol"]),("launch",101,4))
        self.assertEqual(signals(view)["creator_sale"]["value"],1)
        self.assertEqual(signals(view)["early_exit"]["value"],1)
        self.assertIsNone(signals(view)["holder_concentration"]["value"])
        self.assertNotIn(CREATOR,json.dumps(view))

    def test_no_birth_inferred_or_cross_mint(self):
        for i, logs in enumerate((
            create_logs(ts=98), create_logs(suffix=False), create_logs(quote=bytes([4])*32),
            create_logs()+["Log truncated"],create_logs(mint_raw=bytes([20])*32),
        )):
            self.risk.ingest(101,f"bad{i}",10,[],logs)
        self.risk.ingest(102,"first",11,[row(102,OTHER,True),row(102,CREATOR,True,mint=OTHER)],[])
        view=self.risk.snapshot(102,online=True)
        self.assertEqual((view["window_kind"],view["window_start"]),("observation",102))
        self.assertEqual(signals(view)["buyer_roles"]["value"],1)
        self.assertIsNone(signals(view)["creator_sale"]["value"])

    def test_distinct_signatures_and_no_intraslot_order_inference(self):
        self.risk.ingest(102,"a",11,[row(102,OTHER,True), row(102,BUY_B,True)],[])
        self.risk.ingest(102,"a",11,[row(102,OTHER,False)],[])
        self.risk.ingest(102,"b",11,[row(102,OTHER,False),row(102,BUY_B,True)],[])
        view=self.risk.snapshot(102,online=True)
        self.assertEqual(view["totals"]["trades"],4)
        self.assertEqual(signals(view)["same_slot"]["value"],1)
        self.assertIsNone(signals(view)["early_exit"]["value"])

    def test_window_expiry_and_reset(self):
        self.risk.ingest(101,"a",11,[row(101,OTHER,True)],[])
        self.risk.ingest(160,"b",12,[row(160,OTHER,False)],[])
        self.risk.ingest(161,"c",13,[row(161,OTHER,True)],[])
        self.assertEqual(self.risk.snapshot(1000,online=True)["totals"]["trades"],2)
        self.assertEqual(self.risk.snapshot(161,online=False)["status"],"stale")
        self.risk.reset(connected_at=170)
        self.assertIsNone(self.risk.snapshot(171,online=True)["totals"]["trades"])
        self.assertEqual(self.risk.snapshot(171,online=True,valid_venue=False)["status"],"unavailable")

    def test_existing_real_offline_chart_schema(self):
        path=Path(__file__).parent / "research/live_research_models/archive_chart.json"
        if not path.exists():
            path=Path("research/live_research_models/archive_chart.json")
        data=json.loads(path.read_text())
        view=lr.archive_risk(data)
        self.assertEqual(view["window_kind"],"archive")
        self.assertGreater(view["totals"]["volume_sol"],0)
        self.assertGreater(view["totals"]["trades"],0)
        self.assertIsNone(view["totals"]["buy_sol"])
        self.assertTrue(all(s["value"] is None for s in view["signals"]))
        self.assertEqual(len(view["bins"]),6)


if __name__=="__main__":
    unittest.main()
