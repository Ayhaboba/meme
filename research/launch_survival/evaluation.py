"""Conservative status and uncertainty rules for archived risk-head evaluations."""
from collections import defaultdict
import math

MIN_TEST_POSITIVES = 100
MIN_TEST_UTC_DAYS = 5
TARGET_TEST_UTC_DAYS = 7
MIN_CALIBRATION_POSITIVES = 50
DAY_BOOTSTRAP_RESAMPLES = 1000


def status(test_y, test_times_ms, calibration_y):
    positives=sum(test_y)
    cal=sum(calibration_y)
    days=sorted({int(t)//86_400_000 for t in test_times_ms})
    reasons=[]
    if positives<MIN_TEST_POSITIVES:
        reasons.append('test_positives_below_100')
    if len(days)<MIN_TEST_UTC_DAYS:
        reasons.append('test_utc_days_below_5')
    if cal<MIN_CALIBRATION_POSITIVES:
        reasons.append('calibration_positives_below_50')
    return {
        'use_status':'pilot_only' if reasons else 'external_validation_pending',
        'confidence_status':'low_confidence' if reasons else 'unverified',
        'calibration_status':'weak' if cal<MIN_CALIBRATION_POSITIVES else 'external_check_pending',
        'test_days':len(days),'test_positives':positives,'calibration_positives':cal,
        'live_allowed':False,'ranking_allowed':False,'reasons':reasons,
        'day_block_ci':None,
    }


def precision_recall_at_tenth(y, score):
    """Select ceil(n/10); ties at the cutoff share the remaining selection mass uniformly."""
    if len(y)!=len(score) or len(y)==0:
        return None
    if not all(math.isfinite(float(v)) for v in score):
        raise ValueError('Nonfinite ranking score')
    n=len(y); positives=int(sum(y)); k=(n+9)//10
    boundary=sorted(score,reverse=True)[k-1]
    above=[l for l,s in zip(y,score) if s>boundary]
    tied=[l for l,s in zip(y,score) if s==boundary]
    hits=sum(above)+sum(tied)*(k-len(above))/len(tied)
    return {'n':n,'selection_k':k,'precision':float(hits/k),'recall':float(hits/positives) if positives else None,
            'ties_at_cutoff':len(tied),'prevalence':positives/n}


def daily_metrics(y, rank, calibrated, times_ms):
    from datetime import date, timedelta
    from sklearn.metrics import average_precision_score, brier_score_loss
    by=defaultdict(list)
    for i, t in enumerate(times_ms):
        by[int(t)//86_400_000].append(i)
    out={}
    for day, ii in sorted(by.items()):
        yy=y[ii]; pp=calibrated[ii]
        positives=int(yy.sum())
        out[str(date(1970,1,1)+timedelta(days=day))]={
            'n':len(ii),'pos':positives,'brier_calibrated':float(brier_score_loss(yy,pp)),
            'ap':float(average_precision_score(yy,rank[ii])) if 0<positives<len(ii) else None}
    return out


def day_block_ci(y, rank, calibrated, times_ms, *, seed):
    """Whole UTC-day clusters, pooled records per replicate; no row-based fallback."""
    import numpy as np
    if int(sum(y))<MIN_TEST_POSITIVES:
        return None
    days=defaultdict(list)
    for i,t in enumerate(times_ms):
        days[int(t)//86_400_000].append(i)
    if len(days)<MIN_TEST_UTC_DAYS:
        return None
    from sklearn.metrics import average_precision_score,brier_score_loss
    blocks=list(days.values())
    rng=np.random.default_rng(seed)
    values=[]
    for _ in range(DAY_BOOTSTRAP_RESAMPLES):
        ix=np.concatenate([blocks[b] for b in rng.integers(len(blocks),size=len(blocks))])
        yy=y[ix]
        if not 0<yy.sum()<len(yy):
            continue
        values.append([average_precision_score(yy,rank[ix]),brier_score_loss(yy,calibrated[ix])])
    if len(values)<.95*DAY_BOOTSTRAP_RESAMPLES:
        return None
    lo,hi=np.quantile(values,[.025,.975],axis=0)
    return {'utc_days':len(blocks),'resamples':DAY_BOOTSTRAP_RESAMPLES,'accepted':len(values),
            'ap':list(map(float,(lo[0],hi[0]))),'brier_calibrated':list(map(float,(lo[1],hi[1])))}
