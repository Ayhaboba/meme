from dataclasses import replace
import unittest

from research.marathon_structure import calendar, continuous
from research.marathon_structure.test_run import row


def book(*times):
    return [row(t=t,id=str(i)) for i,t in enumerate(times)]


def seconds(rows):
    return [r.decision_time for r in rows]


class DispatchChecks(unittest.TestCase):
    def test_equal_archived_second_abstains_in_tie_guard(self):
        r=book(1,1,5,6)
        self.assertEqual(seconds(calendar.dispatch(r,"anchor",30.)),[1,1,5,6])
        self.assertEqual(seconds(calendar.dispatch(r,"ties_wait",30.)),[5,6])
        self.assertEqual(seconds(calendar.dispatch(r,"pulse_pause",30.)),[])

    def test_cooldown_time_and_count_are_distinct(self):
        r=book(1,2,3,7,9,10,40)
        self.assertEqual(seconds(calendar.dispatch(r,"cooldown_8",30.)),[1,9,40])
        self.assertEqual(seconds(calendar.dispatch(r,"skip_events_4",30.)),[1,10])

    def test_depth_cooldown_uses_selected_previous_depth(self):
        r=[replace(q,depth_sol=10) for q in book(1,5,10,13,16,30)]
        r[3]=replace(r[3],depth_sol=35)
        self.assertEqual(seconds(calendar.dispatch(r,"cooldown_depth",32.)),[1,13,30])

    def test_not_retroactively_confirming_arrivals_with_future(self):
        r=book(1,13,15,37)
        self.assertEqual(seconds(calendar.dispatch(r[:1],"confirm_two",30.)),[])
        self.assertEqual(seconds(calendar.dispatch(r,"confirm_two",30.)),[13,15])
        self.assertEqual(seconds(calendar.dispatch(r,"episode_start",30.)),[1,37])

    def test_rolling_cap_boundary(self):
        r=book(15,16,17,29,35,36,37)
        self.assertEqual(seconds(calendar.dispatch(r,"rolling_two20",30.)),[15,16,35,36])
        self.assertEqual(seconds(calendar.dispatch(r,"bucket_10",30.)),[15,29,35])

    def test_burst_veto_counts_raw_including_previously_rejected(self):
        r=book(1,2,3,4,5,12,22)
        self.assertEqual(seconds(calendar.dispatch(r,"burst_veto",30.)),[1,2,3,22])

    def test_matched_draws_equal_predispatch_keys_and_random_symmetric(self):
        b=book(1,3,10,25,30,40)
        paths,strict,n=calendar.matched_raw(b,b[1:4],123,12)
        self.assertTrue(strict)
        self.assertEqual(n,3)
        self.assertEqual([len(x) for x in paths],[3]*12)
        self.assertEqual(paths,calendar.matched_raw(b,b[1:4],123,12)[0])

    def test_calendar_boundary_uses_contract_not_outcome(self):
        earlier=row(t=86400-12,id="ok")
        boundary=row(t=86400-11,id="reject",status="no_fill")
        self.assertTrue(calendar.intraday_contract(earlier))
        self.assertFalse(calendar.intraday_contract(boundary))
        self.assertFalse(calendar.intraday_contract(replace(boundary,label_ready_time=boundary.decision_time+1)))

    def test_continuous_sensitivity_does_not_release_unknown_at_midnight(self):
        unknown=row(t=86380,id="old",status="unknown")
        later=row(t=86420,id="new")
        a=continuous.unchanged_signal_cash([[unknown],[later]],{"old":(False,False),"new":(False,False)})
        self.assertEqual(a["base"]["counts"]["signals"],2)
        self.assertEqual(a["base"]["counts"]["attempts"],1)
        self.assertEqual(a["base"]["free_usd"],19.25)

    def test_account_unknown_restricts_after_self_match(self):
        b=book(1,29,59)
        flags={r.id:(False,False) for r in b}
        flags["0"]=(False,True)
        s=calendar.summarize_account(calendar.dispatch(b,"episode_start",30.),flags)
        self.assertEqual(s["base"]["counts"]["priced_exits"],3)
        self.assertEqual(s["tie_adverse"]["counts"]["unknown"],1)
        self.assertEqual(s["tie_adverse"]["free_usd"],19.25)


if __name__=="__main__":
    unittest.main()
