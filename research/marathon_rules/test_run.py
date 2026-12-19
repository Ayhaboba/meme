from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from research.sequence_retrain.run import Row
from research.marathon_rules.extensions import (
    CONTEXTS, SIGNALS, SHAPES, predictions_ext, protocol_ext, shape_features)
from research.marathon_rules.run import (
    BANK, INTERACTIONS, frozen_protocol, passes, percentile, prediction,
    primitive_features, save_frozen, screen)


def row(name='A', t=100, depth=30., status='closed', net=.5):
    steps=(
        (.69,.69,.8,.69,.0,np.log1p(depth),1.),
        (0.,0.,0.,0.,0.,0.,0.),
        (1.1,.69,.2,.69,-.02,np.log1p(depth+1.),1.),
        (1.1,.69,.9,.69,.03,np.log1p(depth+2.),1.),
    )
    return Row(name,name,'pump-sol','archive_proxy','x',t,steps,(t-4,t-3,t-2,t-1),
               net if status=='closed' else None,
               True if status=='closed' else False,
               t+10,status,t+1,t+3 if status=='closed' else None,t+10,.01,0.,999.)


class BankTests(unittest.TestCase):
    def test_feature_clock_and_reserve(self):
        r=row()
        f,d=primitive_features(r)
        self.assertAlmostEqual(d,32.)
        self.assertAlmostEqual(f['occupied'],.75)
        self.assertAlmostEqual(f['r_full'],.03)
        self.assertEqual(f['gap'],-2)
        self.assertEqual(f['fresh'],-1)
        with self.assertRaisesRegex(ValueError,'noncausal'):
            primitive_features(replace(r,step_times=(96,97,98,100)))

    def test_each_shape_defined_at_three_ticks_and_no_name_dups(self):
        f,d=shape_features(row())
        self.assertEqual(set(f),{a[0] for a in SHAPES})
        self.assertEqual(len(f),len(SHAPES))
        self.assertTrue(all(np.isfinite(v) for v in f.values()))
        self.assertAlmostEqual(d,32.)

    def test_percentile_never_uses_evaluation_distribution(self):
        x=np.array([1.,2.,3.,np.nan])
        y=np.array([0.,2.,4.,5.])
        np.testing.assert_array_equal(percentile(x,y),[.25,.5,.5,np.nan])

    def test_complete_primary_bank_manifest(self):
        idx={p[3]:i for i,p in enumerate(BANK)}
        mats=[np.arange(100*len(idx),dtype=float).reshape((100,len(idx)))]*3
        self.assertEqual(len(list(prediction(mats,None,idx,'A'))),len(BANK)*5)
        self.assertEqual(len(list(prediction(mats,None,idx,'B'))),len(INTERACTIONS)*5)

    def test_moderators_use_only_training_state_bounds(self):
        idx={p[3]:i for i,p in enumerate(BANK)}
        x=np.linspace(0,100,101)
        train=np.column_stack([x]*len(idx))
        test=train.copy()
        test[:,idx['depth']]+=50.
        rs=list(predictions_ext([train,train,test],idx,'C'))
        rec=next(r for r in rs if r[0]=='ret_recent__deep')
        self.assertEqual(rec[4],95.)
        self.assertEqual(sum(rec[6][0]),51)
        self.assertEqual(sum(rec[6][1]),101)
        self.assertEqual(len(rs),len(SIGNALS)*len(CONTEXTS))

    def test_locked_unknown_and_control_support(self):
        rows=[row('A'),row('B',t=120,status='unknown'),row('C',t=140)]
        y=np.array([True,True,True])
        out=screen(rows,y,y,100,5)
        self.assertFalse(out['matched_strict'])
        self.assertEqual(out['base']['counts']['priced_exits'],1)
        self.assertEqual(out['base']['counts']['busy'],1)
        self.assertEqual(out['base']['locked_principal_usd'],.75)
        self.assertFalse(passes(out))

    def test_without_single_winner_cannot_pass(self):
        rows=[row('A'),row('B',t=120),row('C',t=130),row('D',t=140)]
        out=screen(rows,np.array([True,False,False,False]),np.ones(4,dtype=bool),100,12)
        self.assertGreater(out['base']['free_usd'],20.)
        self.assertAlmostEqual(out['base']['free_net_without_best_priced_contribution'],0.)
        self.assertFalse(passes(out))

    def test_frozen_bytes_require_same_settings(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'frozen.json'
            x=frozen_protocol('f'*64,2,3)
            self.assertEqual(save_frozen(p,x),save_frozen(p,x))
            with self.assertRaisesRegex(ValueError,'differs'):
                save_frozen(p,protocol_ext(x,'D'))

if __name__=='__main__':
    unittest.main()
