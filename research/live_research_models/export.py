"""Reproduce the two frozen archive regressors and export numeric data only."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from research.marathon_models import run as mb
from research.bank1000.models import execution_settings
from research.marathon_models.models import _factory, sequence, summarized, predictions
from . import output

PIN = {
    'ada_r2': ('adaboost_r2', '17952e1601decdc43aa4a7c1718471f2ad2bcf17bc2ce4f41b96ed277dc6be2e',
               'f23b6e7d460ad50fc4bffbcd4930c636403d4d651bf7601cde8fdf1176976b76'),
    'ols': ('ols', '3a0ff07b42a13d99de8095e124222d06dc48e2b22243758dcb5e2aaedc24127a',
            '987d96eda4daad15a2642d462855c67b4155b74e01241630c598c539630062a5'),
}


def tree_record(est):
    t=est.tree_
    return dict(left=t.children_left.tolist(),right=t.children_right.tolist(),
                feature=t.feature.tolist(),threshold=t.threshold.tolist(),
                value=t.value[:,0,0].tolist())


def reproduce(path,key):
    algorithm,source_sha,prediction_sha=PIN[key]
    prereg=json.loads(mb.PREREG.read_text())
    prereg['source_sha256']=source_sha
    train,valid,test,*_=mb.load(path,prereg)
    prior=summarized(sequence(train))
    oth=summarized(sequence(valid+test))
    center=prior.mean(0)
    width=np.maximum(prior.std(0),1e-7)
    a=np.clip((prior-center)/width,-10.,10.)
    b=np.clip((oth-center)/width,-10.,10.)
    with execution_settings(37.5 if key=='ols' else .75):
        y=mb.targets(train,prereg['additional_adverse_cost_fraction'],cutoff=prereg['split'][0])
    fits=[]; pred=[]
    for j in range(3):
        model=_factory(algorithm,prereg['seed']+j)
        known=np.isfinite(y[:,j])
        model.fit(a[known],y[known,j])
        pred.append(model.predict(b))
        fits.append(model)
    p=np.stack(pred,axis=1)
    p[:,1]=p[:,1].clip(0,1)
    digest=mb.array_hash(p)
    original,_=predictions(algorithm,sequence(train),y,sequence(valid+test),prereg['seed'])
    if not np.allclose(p,original,rtol=0.,atol=1e-12):
        raise ValueError(f'{key}: original MB1 implementation prediction parity failed')
    if mb.array_hash(original)!=prediction_sha:
        raise ValueError(f'{key}: prediction digest mismatch ({digest}); use original versions/BLAS')
    if key=='ols':
        # Also require parity of the original account diagnostic.
        with execution_settings(37.5):
            sim=mb.simul(test,mb.preliminary(test,p[len(valid):]),128,prereg['seed'],
                         prereg['additional_adverse_cost_fraction'])
        base=sim['base']
        if (abs(base['free_usd']-1075.2666096714179)>1e-8
                or base['counts']['priced_exits']!=10 or base['counts']['unknown']):
            raise ValueError('OLS original archive account parity failed')
    out=dict(center=center.tolist(),width=width.tolist(),source_sha256=source_sha,
             original_prediction_sha256=prediction_sha,numeric_refit_prediction_sha256=digest)
    if key=='ada_r2':
        m=fits[1]
        out.update(trees=[tree_record(t) for t in m.estimators_],
                   weights=m.estimator_weights_[:len(m.estimators_)].tolist())
        got=np.asarray([output(out,v,key) for v in oth])
        if not np.allclose(got,p[:,1],rtol=0.,atol=1e-15):
            raise ValueError('AdaBoost numeric export parity failed')
    else:
        out.update(heads=[dict(coef=m.coef_.tolist(),intercept=float(m.intercept_)) for m in fits])
        got=np.asarray([output(out,v,key) for v in oth])
        got[:,1]=np.clip(got[:,1],0.,1.)
        if not np.allclose(got,p,rtol=0.,atol=1e-12):
            raise ValueError('OLS numeric export parity failed')
    return out, [(r.id,x) for r,x in zip(test,oth[len(valid):],strict=True)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--scaled',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        ada,ra=reproduce(args.reference,'ada_r2')
        ols,ro=reproduce(args.scaled,'ols')
        lookup=dict(ro)
        key,x=next((k,v) for k,v in ra if k in lookup)
        if not np.array_equal(x,lookup[key]):
            raise ValueError('first common archive-feature row is not identical')
        data=dict(schema='meme.archived-readonly-forecast.v1',ada_r2=ada,ols=ols,
                  example_summary=x.tolist())
        raw=(json.dumps(data,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n').encode()
        with args.out.open('xb') as f:
            f.write(raw)
        print(sha256(raw).hexdigest())


if __name__=='__main__':
    main()
