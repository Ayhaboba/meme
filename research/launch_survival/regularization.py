"""Fixed train/validation-only ablations; test predictions are never read."""
import math
from .pilot import FEATURES, P, SEED


def validation_diagnostic(rows):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train=[r for r in rows if r[0]=='train' and r[3] is not None]
    validation=[r for r in rows if r[0]=='validation' and r[3] is not None]
    if min((sum(r[3] for r in sample) for sample in (train,validation)),default=0)<P['minimum_model_fit_class']:
        return {'state':'insufficient_positive_train_or_validation'}
    try:
        from lightgbm import LGBMClassifier
    except ImportError:
        return {'state':'lightgbm_not_installed'}
    yt=np.array([r[3] for r in train],dtype=int)
    yv=np.array([r[3] for r in validation],dtype=int)
    if min(int((1-yt).sum()),int((1-yv).sum()))<P['minimum_model_fit_class']:
        return {'state':'insufficient_negative_train_or_validation'}
    xt=np.array([r[2] for r in train],dtype=float); xv=np.array([r[2] for r in validation],dtype=float)
    all_cols=list(range(len(FEATURES))); reduced=[i for i in all_cols if FEATURES[i]!='late_age_s']
    def logistic(c):
        return make_pipeline(StandardScaler(),LogisticRegression(C=c,random_state=SEED))
    def tree(leaf,l2):
        return LGBMClassifier(n_estimators=100,learning_rate=.05,num_leaves=7,max_depth=3,
                min_child_samples=leaf,reg_lambda=l2,random_state=SEED,n_jobs=1,verbosity=-1)
    specs=(
        ('logit_c1', logistic(1.),all_cols),
        ('logit_c01',logistic(.1),all_cols),
        ('logit_c1_without_late_age',logistic(1.),reduced),
        ('lightgbm_leaf20_l2_zero',tree(20,0.),all_cols),
        ('lightgbm_leaf50_l2_one',tree(50,1.),all_cols),
        ('lightgbm_leaf50_l2_one_without_late_age',tree(50,1.),reduced),
    )
    out={}
    for name,est,cols in specs:
        est.fit(xt[:,cols],yt)
        if name.startswith('lightgbm'):
            q=est.booster_.predict(xv[:,cols],num_threads=1)
            raw=est.booster_.feature_importance(importance_type='gain')
            norm=sum(raw)
            importance={} if not math.isfinite(norm) or norm<=0 else {
                FEATURES[i]:float(x/norm) for i,x in zip(cols,raw)}
        else:
            q=est.predict_proba(xv[:,cols])[:,1]
            importance=None
        out[name]={'ap':float(average_precision_score(yv,q)),
                   'brier_uncalibrated':float(brier_score_loss(yv,q)),
                   'in_sample_gain_share':importance}
    return {'state':'exploratory_validation_only_not_used_for_test_selection','n':len(yv),
            'positives':int(yv.sum()),'models':out}
