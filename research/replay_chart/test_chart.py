import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from .__main__ import main
from .model import select, validate
from .view import render


FIX = Path(__file__).with_name("fixture.jsonl")
SAMPLE = [json.loads(x) for x in FIX.read_text(encoding="utf-8").splitlines()]


class ChartTest(unittest.TestCase):
    def write(self, rows, d):
        path = Path(d, "stream.jsonl")
        path.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf-8")
        return path

    def test_user_entrypoint_offline(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d,"r.html")
            empty_network = {"http_proxy":"http://127.0.0.1:1", "https_proxy":"http://127.0.0.1:1"}
            with patch.dict("os.environ", empty_network):
                p = subprocess.run([sys.executable,"-B","-m","research.replay_chart",str(FIX),
                                    "--mint","DEMO","--out",str(out)], capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            page = out.read_text(encoding="utf-8")
            self.assertIn("Синтетический пример", page)
            self.assertNotRegex(page,r'(?is)(<script|https?://|<link\b|<iframe)')
            self.assertIn("nSOL/токен",page)

    def test_refuses_mixed_mints_policies_tiers(self):
        a = SAMPLE[0]
        for extra in ({"mint":"OTHER"}, {"policy":"random"},
                      {"tier":"archive_proxy","source_clock":"archive_event_s"}):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as d:
                f=self.write([a,dict(a,event_id="other",**extra)],d)
                with self.assertRaisesRegex(ValueError,"multiple streams"):
                    select(f)
                self.assertEqual(len(select(f,**{next(iter(extra)):a[next(iter(extra))]})),1)

    def test_unknown_decision_cannot_be_priced_or_tagged_as_fills(self):
        for kind in ("decision","unknown","timeout","gap"):
            with self.subTest(kind=kind):
                r = dict(SAMPLE[0],kind=kind)
                with self.assertRaises(ValueError):
                    validate(r)
                with self.assertRaises(ValueError):
                    validate(dict(r,value=None,unit=None,effective_value=.5,effective_unit="SOL/token"))

    def test_no_fake_fill_from_marginal_quote(self):
        buy = dict(SAMPLE[3]); buy.pop("effective_value"); buy.pop("effective_unit")
        page=render([buy])
        self.assertIn("Цен для этого выбора нет",page)
        # One lane marker, zero markers on the price axis.
        self.assertEqual(page.split('<svg class="chart-narrow"')[0].count('data-kind="buy"'),1)
        self.assertIn('0 из 1 демоисполнений',page)

    def test_unknown_not_at_zero_and_not_sale(self):
        page=render([SAMPLE[-1]])
        self.assertIn('data-kind="unknown"',page)
        self.assertNotIn('data-kind="sell"',page)
        self.assertIn("Цен для этого выбора нет",page)

    def test_seconds_and_clock_stay_explicit(self):
        row=dict(SAMPLE[0],tier="archive_proxy",source_clock="archive_event_s",time_s=1783987205)
        page=render([validate(row)])
        self.assertIn("2026-07-14 00:00:05",page)
        self.assertIn("Архивный прокси",page)
        for changes in ({"time_s":1.5},{"time_s":True},{"source_clock":"synthetic_s"}):
            with self.assertRaises(ValueError):
                validate(dict(row,**changes))

    def test_bad_values_and_duplicate_ids_rejected(self):
        for bad in (0,-1,None,True,float("nan"),float("inf"),"1"):
            with self.assertRaises(ValueError):
                validate(dict(SAMPLE[0],value=bad))
        with self.assertRaises(ValueError):
            validate(dict(SAMPLE[0],unit="USD/token"))
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"duplicate"):
                select(self.write([SAMPLE[0],SAMPLE[0]],d))

    def test_no_interpolated_sparse_or_intrasecond_quotes(self):
        q=SAMPLE[0]
        def q_at(t, val):
            return dict(q,time_s=t,value=val)
        # Only 1->2 is unambiguous. 2->4 skips a second; 4 is ambiguous; 6 flags an explicit gap.
        rows = [q_at(1,1),q_at(2,2),q_at(4,3),q_at(4,4),q_at(5,2),q_at(6,5),dict(SAMPLE[6],time_s=6)]
        page=render(rows)
        self.assertEqual(page.split('<svg class="chart-narrow"')[0].count('class="adjacent"'),1)
        self.assertEqual(page.split('<svg class="chart-narrow"')[0].count('class="range"'),1)
        self.assertIn('class="gapline"',page)

    def test_blocked_and_wait_are_not_signals(self):
        for why in ("wait","blocked_unresolved","unknown_reason"):
            page=render([dict(SAMPLE[1],reason=why)])
            self.assertIn('data-kind="wait_decision"',page)
            self.assertNotIn('data-kind="signal"',page)
        self.assertIn('data-kind="signal"',render([SAMPLE[1]]))

    def test_same_second_actions_counted_not_invented_or_lost(self):
        a=SAMPLE[1]
        page=render([a,dict(a,event_id="2")])
        self.assertEqual(page.split('<svg class="chart-narrow"')[0].count('data-kind="signal"'),1)
        self.assertIn('событий: 2',page)
        self.assertIn('class="multi"',page)

    def test_filter_list_limit_and_bad_file(self):
        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main([str(FIX),"--list"]),0)
        self.assertIn("DEMO\tcandidate\tsynthetic\t9",out.getvalue())
        self.assertEqual(len(select(FIX,start=8,end=8)),2)
        with self.assertRaisesRegex(ValueError,"narrow"):
            select(FIX,max_rows=2)
        with tempfile.TemporaryDirectory() as d,redirect_stderr(io.StringIO()):
            target=Path(d,"r.html")
            self.assertEqual(main([str(FIX),"--mint","absent","--out",str(target)]),2)
            self.assertFalse(target.exists())

    def test_untrusted_labels_are_plain_text(self):
        row = dict(SAMPLE[-1],mint="<demo>",opportunity_id="</td> and more",reason="</title><b>x</b>")
        page=render([row])
        self.assertNotIn("<demo>",page)
        self.assertNotIn("</title><b>x</b>",page)
        self.assertIn("&lt;demo&gt;",page)
        self.assertIn("&lt;/td&gt; and more",page)


if __name__ == "__main__":
    unittest.main()
