import unittest

from controls import configure
from feed import CapitalLocked, Monitor
from test_agent import Mock


class PaperSettingsTests(unittest.TestCase):
    def setUp(self):
        previous = configure({})
        self.addCleanup(configure, previous)
        self.monitor = Monitor()
        configure(dict(profile=20, percent=5, dd=10))

    def test_limit_capital_separate_models_and_lot(self):
        m = self.monitor
        v = m.change_settings(dict(profile=100, capital=10000, percent=12.5))
        self.assertEqual(v['capital'], 10000)
        self.assertEqual(v['accounts'][20]['start'], 20)
        a = m.agents[100]
        self.assertEqual((a.start, a.cash, a.peak), (10000, 10000, 10000))
        self.assertEqual(list(a.sizes), [2.5, 3.75, 5.])
        self.assertEqual(a.entry_cap(), 5.)
        v = m.change_settings(dict(capital=20, profile=100))
        self.assertEqual(v['capital'], 20)
        self.assertEqual(list(v['accounts'][100]['model_sizes']), [2.5, 3.75, 5.])

    def test_invalid_is_atomic(self):
        original = configure({})
        for invalid in [10000.01, 0, -1, 1.001, float('nan'), float('inf'), True, '10000', None]:
            with self.subTest(capital=invalid), self.assertRaises(ValueError):
                self.monitor.change_settings(dict(profile=100, capital=invalid, percent=12.5))
            self.assertEqual(configure({}), original)
            self.assertEqual(self.monitor.agents[100].start, 100.)
        with self.assertRaises(ValueError):
            self.monitor.change_settings(dict(capital=10000, hold=601))
        self.assertEqual(self.monitor.agents[20].start, 20.)

    def test_unknown_stays_unresolved_and_preserves_settings(self):
        m = self.monitor
        a = m.agents[20]
        a.n = Mock()
        rec = dict(mint='m', size=.5, kind='OPEN', reviews=[], buy=1)
        a.book.append(rec)
        a.p = dict(mint='m', size=.5, rec=rec, qty=1)
        a.cash -= .5
        a.close(2, 0, 'UNKNOWN', 'quote_deadline')
        original = (a.start, a.cash, a.peak, a.locked, a.unresolved, a.book.copy())
        self.assertIsNotNone(a.unresolved)
        with self.assertRaises(CapitalLocked):
            m.change_settings(dict(profile=20, capital=10000, dd=33))
        self.assertEqual((a.start, a.cash, a.peak, a.locked, a.unresolved, a.book), original)
        self.assertEqual(configure({})['dd'], 10)
        state = m.change_settings(dict(profile=20, capital=20, dd=33))
        self.assertFalse(state['accounts'][20]['editable'])
        self.assertTrue(state['accounts'][20]['occupied'])
        self.assertEqual(state['dd'], 33)


if __name__ == '__main__':
    unittest.main()
