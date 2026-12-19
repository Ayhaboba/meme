import base64
import struct
import unittest

from feed import PROGRAM, TAG
from research.marathon_validation.program_proof import classify_logs, qualify
from test_live_clock_integration import MINT, sample


def expanded_logs(quote_bytes, wall=100):
    _, logs, _=sample(wall)
    raw=base64.b64decode(logs[1][14:])
    raw+=(b"\x00"*(258-len(raw)))+struct.pack("<I",0)+bytes(1+32)+struct.pack("<I",0)+quote_bytes
    return [logs[0],"Program log: Instruction: BuyV2","Program data: "+base64.b64encode(raw).decode(),logs[-1]]


class ProgramProbeControls(unittest.TestCase):
    def test_existing_short_legacy_parser_is_used(self):
        _,logs,_=sample(100)
        rows,d=classify_logs(logs,100)
        self.assertEqual(qualify(rows,logs),[MINT])
        self.assertEqual(d["short_legacy_trade_shape"],1)
        self.assertEqual(d["trade_rows_actually_decoded"],1)

    def test_modern_shapes_do_not_turn_non_native_into_sol(self):
        yes=expanded_logs(bytes(32))
        rows,d=classify_logs(yes,100)
        self.assertEqual(qualify(rows,yes),[MINT])
        self.assertEqual(d["extended_native_or_zero_quote_shape"],1)
        self.assertEqual(d["ix_BuyV2"],1)
        no=expanded_logs(bytes(range(32)))
        rows,d=classify_logs(no,100)
        self.assertEqual(rows,[])
        self.assertEqual(d["explicit_non_native_quote"],1)

    def test_clock_age_and_same_mint_ambiguity_never_claimed(self):
        _,logs,_=sample(100)
        rows,d=classify_logs(logs,116)
        self.assertEqual(rows,[])
        self.assertEqual(d["event_clock_over_15s"],1)
        rows,_=classify_logs(logs,100)
        self.assertEqual(qualify(rows*2,logs),[])
        self.assertEqual(qualify(rows,logs[:-1]),[])
        self.assertTrue(logs[-1].startswith("Program "+PROGRAM))


if __name__=="__main__":
    unittest.main()
