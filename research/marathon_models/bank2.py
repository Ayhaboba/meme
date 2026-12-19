"""Second preregistered exploratory model bank; no end-of-day model shopping."""
from __future__ import annotations

import time
import warnings

from . import alternatives, outcome, run


def method(name,x,y,xe,train,valid,test,yv,yt,prereg):
    start=time.monotonic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if name in outcome.EVENT_MODELS:
            p,notes=outcome.fit_predict(name,x,y,xe,train,prereg)
        elif name in {"deep_sets","decay_rnn"}:
            from .advanced_neural import fit_predict
            p,notes=fit_predict(name,x,y,xe,prereg["seed"])
        else:
            p,notes=alternatives.fit_predict(name,x,y,xe,train,prereg)
    counts={}
    for w in caught:
        n=w.category.__name__
        counts[n]=counts.get(n,0)+1
    notes.extend(f"{k}: {v}" for k,v in sorted(counts.items()))
    return run.evaluate_predictions(name,p,notes,valid,test,yv,yt,prereg,start,
                                    loc_only=(name=="lower_expectile"))


if __name__=="__main__":
    run.run(run.parse_args(),prereg_file=run.PREREG.with_name("prereg2.json"),evaluator=method,bank_id="MB2")
