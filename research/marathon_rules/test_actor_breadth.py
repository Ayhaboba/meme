from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from research.marathon_rules.actor_breadth import (
    RULE_LIST, derived_rows, features, hhi, matched_window)
from research.marathon_rules.test_run import row


def trade(t, who, side=True, v=1., price=1.):
    return t,who,side,v,30.,price


class ActorBreadthTests(unittest.TestCase):
    def test_strict_window_and_future_rejection(self):
        tape=[trade(80,'a'),trade(85,'a'),trade(86,'a'),trade(99,'b'),trade(100,'c')]
        self.assertEqual([x[0] for x in matched_window(tape,100)],[86,99])
        with self.assertRaisesRegex(ValueError,'non-causal'):
            features(tape,100,{},86)

    def test_identity_permutation_and_same_second_ties(self):
        tape=[trade(90,1,True,1.3,1.),trade(90,2,True,2.4,1.1),
              trade(95,4,False,.5,.9),trade(99,1,True,1.6,1.3),trade(99,3,True,1.1,1.4)]
        fs,d=features(tape,100,{1:2,2:1,4:2},86)
        mapped={1:5,2:7,3:9,4:11}
        other=[(t,mapped[k],*r) for t,k,*r in reversed(tape)]
        ff,dd=features(other,100,{5:2,7:1,11:2},86)
        self.assertEqual(set(fs),{x[0] for x in RULE_LIST})
        self.assertEqual(dd,d)
        for k,v in fs.items():
            if math.isnan(v):
                self.assertTrue(math.isnan(ff[k]),k)
            else:
                self.assertAlmostEqual(v,ff[k],msg=k)

    def test_history_only_strictly_past_others(self):
        target=replace(row(),mint='self')
        tapes={'self':[trade(59,'alice'),trade(90,'alice'),trade(91,'bob'),trade(92,'cam')],
               'older':[trade(85,'alice'),trade(85,'bob')],
               'boundary':[trade(86,'alice'),trade(86,'cam')],
               'future':[trade(105,'cam')]}
        got=[]
        def intercept(tape,t,history,prefix_start):
            got.append((sorted(history.values()),[i[0] for i in tape],prefix_start))
            return {},None
        with patch('research.marathon_rules.actor_breadth.features',intercept):
            derived_rows(tapes,[target])
        self.assertEqual(got,[([0,1,1],[90,91,92],86)])

    def test_count_concentration_same_volume_differs(self):
        self.assertAlmostEqual(hhi([3,3,3,3]),.25)
        self.assertGreater(hhi([9,1,1,1]),hhi([3,3,3,3]))

    def test_missing_ids_do_not_fill_as_one_pseudoperson(self):
        tape=[trade(90,'a'),trade(92,'b'),trade(94,'c'),trade(96,''),trade(96,'')]
        fs,_=features(tape,100,{},86)
        self.assertEqual(fs,{})

    def test_all_sixty_are_hypothesis_rows(self):
        self.assertEqual(len(RULE_LIST),60)
        self.assertEqual(len({name for name,_,_ in RULE_LIST}),60)

if __name__=='__main__':
    unittest.main()
