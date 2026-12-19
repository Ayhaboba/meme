"""Small fixed-action contract for Oracle labels versus the paper Agent."""
from decimal import Decimal as D
import unittest
from unittest.mock import patch

from agent import Agent
from model import K
from oracle import FEATURES, H, Q, actions, np


class FixedAction:
    # Freeze ranking/entry inputs; exercise real Agent gates and execution.
    exit = None

    def __init__(self, horizon, size, enter=True):
        self.target = H.index(horizon) * len(Q) + Q.index(size)
        self.enter = enter

    def forecast(self, X):
        p = np.zeros((len(X), 3 * K + 20))
        p[:, self.target] = 0.05
        p[:, 3 * K + 1] = 0.9
        prior = np.full((len(X), 4), 0.3)
        if not self.enter:
            prior[:, 0] = 0.
        return p, prior


ENTRY = (40., 1e8)
EXIT = (48., 0.9e8)


def tape(*quotes):
    # t=1 is deliberately the most profitable but unavailable entry quote.
    return dict(((0, (25., 1e8)), (1, (20., 2e8)), *quotes))


def oracle_at_start(quotes, h, size):
    times, reserves = zip(*sorted(quotes.items()))
    x, y = np.array(reserves).T
    fill, elapsed, pnl, _ = actions(np.array(times), x, y)
    i, j = H.index(h), Q.index(size)
    filled = bool(fill[0])
    exit_at = int(elapsed[0, i])
    return (filled, None if exit_at < 0 else exit_at, float(pnl[0, i, j]))


def paper_at_start(quotes, h, size, *, enter=True, limit=None):
    a = Agent(FixedAction(h, size, enter=enter), limit=limit)
    by_t = {}
    X = np.zeros((1, len(FEATURES)))
    X[0, -4] = np.log(40.)
    exit_request_at = 2 + h - 1
    # Match the oracle's fixed horizon, not the live neural exit algorithm.
    def fixed_review(_net, _feat, _order, t, _limit):
        return dict(age=t-2, action='SELL' if t == exit_request_at else 'HOLD')

    with patch('agent.review', side_effect=fixed_review):
        for t in range(max(max(quotes), 2 + h + 3) + 1):
            a.step(t, {'m': quotes[t]} if t in quotes else {}, X, allow=t == 0)
            by_t[t] = tuple(event[1] for event in a.events)
    return a, by_t


def manual_pnl(size):
    # An independent Decimal arithmetic check with frozen dollars/SOL, platform
    # fee, fixed SOL fee and 0.25% haircut on each side.
    stake, sol, fee, fixed, haircut = map(D, (str(size), '57.75', '.0125', '.00013', '.9975'))
    x, y = map(lambda z: D(str(z)), ENTRY)
    out_x, out_y = map(lambda z: D(str(z)), EXIT)
    spend = (stake / sol - fixed) / (1 + fee)
    qty = y * spend / (x + spend) * haircut
    proceeds = (out_x * qty / (out_y + qty) * (1 - fee) * haircut - fixed) * sol
    return float(proceeds - stake)


class OracleParityTests(unittest.TestCase):
    def test_wait_has_no_transaction(self):
        quotes = tape((2, ENTRY), (3, EXIT))
        p, times = paper_at_start(quotes, 1, .5, enter=False)
        self.assertEqual(p.book, [])
        self.assertEqual(p.note, 'WAIT')
        self.assertEqual(p.cash, 20.)
        self.assertTrue(all(not events for events in times.values()))
        # WAIT is the explicit cash-preserving alternative to the action grid,
        # not a column of oracle.actions (nor a status of an unfilled entry).
        self.assertTrue(oracle_at_start(quotes, 1, .5)[0])

    def test_no_entry_when_due_price_is_missing(self):
        quotes = tape((3, ENTRY), (4, EXIT))
        self.assertEqual(oracle_at_start(quotes, 1, .5), (False, None, 0.))
        p, times = paper_at_start(quotes, 1, .5)
        self.assertEqual(times[1], ())
        self.assertEqual(times[2], ('CANCEL',))
        self.assertEqual(times[3], ())
        self.assertEqual(p.book[0]['kind'], 'CANCEL')
        self.assertEqual(p.cash, 20.)

    def test_all_45_fixed_actions_match_on_exact_exit(self):
        for h in H:
            for size in Q:
                with self.subTest(h=h, size=size):
                    quotes = tape((2, ENTRY), (2+h, EXIT))
                    fill, at, pnl = oracle_at_start(quotes, h, size)
                    p, times = paper_at_start(quotes, h, size)
                    self.assertTrue(fill)
                    self.assertEqual(at, 2+h)
                    self.assertEqual(times[1], ())
                    self.assertIn('BUY', times[2])
                    self.assertEqual(times[2+h], ('SELL',))
                    self.assertEqual(p.book[0]['size'], size)
                    self.assertEqual(p.book[0]['buy'], 2)
                    self.assertEqual(p.book[0]['end'], at)
                    self.assertAlmostEqual(pnl, manual_pnl(size), places=11)
                    self.assertAlmostEqual(p.book[0]['pnl'], pnl, places=11)
                    self.assertAlmostEqual(p.summary()['execution']['known_pnl'], pnl, places=11)

    def test_one_second_late_exit_matches_at_medium_horizon(self):
        quotes = tape((2, ENTRY), (6, EXIT))
        fill, at, pnl = oracle_at_start(quotes, 3, .5)
        p, events = paper_at_start(quotes, 3, .5)
        self.assertEqual((fill, at), (True, 6))
        self.assertEqual(events[5], ())
        self.assertEqual(events[6], ('SELL',))
        self.assertAlmostEqual(p.book[0]['pnl'], pnl, places=11)

    def test_missing_exit_is_unknown_and_full_loss_only_in_stress(self):
        quotes = tape((2, ENTRY), (9, EXIT))  # beyond the h=3 deadline t=8
        self.assertEqual(oracle_at_start(quotes, 3, .5), (True, None, -.5))
        p, events = paper_at_start(quotes, 3, .5)
        self.assertEqual(events[8], ('UNKNOWN',))
        self.assertEqual(events[9], ())
        self.assertIsNone(p.book[0]['proceeds'])
        s = p.summary()['execution']
        self.assertEqual((s['known_pnl'], s['stress_pnl'], s['unknown_by_reason']),
                         (0., -.5, {'quote_deadline': 1}))

    def test_horizon_boundary_requires_same_holding_limit(self):
        # Oracle caps target+grace at entry+15. Agent with the equivalent
        # 15-second hard limit agrees; default unrestricted Agent allows +3.
        quotes = tape((2, ENTRY), (18, EXIT))  # h=15 target t=17
        self.assertEqual(oracle_at_start(quotes, 15, .5), (True, None, -.5))
        p, events = paper_at_start(quotes, 15, .5)
        self.assertEqual(events[18], ('SELL',))
        self.assertEqual(p.summary()['execution']['unknown_count'], 0)
        self.assertAlmostEqual(p.book[0]['pnl'], manual_pnl(.5), places=11)
        capped, events = paper_at_start(quotes, 15, .5, limit=15)
        self.assertEqual(events[17], ('UNKNOWN',))
        self.assertEqual(events[18], ())
        self.assertIsNone(capped.book[0]['proceeds'])
        self.assertEqual(capped.summary()['execution']['stress_pnl'], -.5)


if __name__ == '__main__':
    unittest.main()
