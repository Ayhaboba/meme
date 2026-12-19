"""Local MELT-prefix HGB research inference. No network or pickle at runtime."""
import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

AGE = 60
VERSION = "melt-prefix-hgb-v1"
SCHEMA = "native-sol-60s-order-invariant-v1"
APPLICABILITY = "provisional / conditional-on-migration cohort"
DEFAULT_ARTIFACT = Path(__file__).resolve().parents[2] / "data/melt-prefix-hgb-v1.json"
FEATURE_NAMES = ("log1p_sol_volume", "log1p_trades", "occupied_fraction",
                 "buy_fraction", "net_buy_sol_fraction", "volume_first_15s",
                 "volume_last_15s", "max_observed_gap_fraction")


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def features_from_rows(rows, birth):
    """Use only the half-open chain-time prefix. Signed SOL <0 means BUY.

    Caller enforces exact mint/quote, unique log events and uninterrupted
    receipt. Intra-slot packet order is intentionally unused.
    """
    if type(birth) is not int or birth < 0:
        return None
    samples = []
    for row in rows:
        try:
            t, v = row
            if type(t) is not int:
                return None
            if not birth <= t < birth + AGE:
                continue
            if not _number(v) or not v:
                return None
            samples.append((t-birth, float(v)))
        except (ValueError, TypeError, OverflowError):
            return None
    if not samples:
        return None
    # Stable accumulation regardless of arrival order or same-slot repeat.
    samples.sort()
    sol = math.fsum(abs(v) for _,v in samples)
    seconds = sorted({t for t,_ in samples})
    max_gap = max(y-x for x,y in zip([0,*seconds], [*seconds,AGE]))
    x = (
        math.log1p(sol), math.log1p(len(samples)), len(seconds)/AGE,
        sum(v<0 for _,v in samples)/len(samples), -math.fsum(v for _,v in samples)/sol,
        math.fsum(abs(v) for t,v in samples if t<15)/sol,
        math.fsum(abs(v) for t,v in samples if t>=45)/sol, max_gap/AGE,
    )
    return x if all(map(_number,x)) else None


def _sigmoid(z):
    if z >= 0:
        return 1/(1+math.exp(-z))
    e = math.exp(z)
    return e/(1+e)


def _tree_values(tree, n):
    if not isinstance(tree,list) or not 1 <= len(tree) <= 29:
        raise ValueError("invalid tree")
    seen=set()
    todo=[0]
    while todo:
        i=todo.pop()
        if type(i) is not int or not 0 <= i < len(tree) or i in seen:
            raise ValueError("invalid HGB topology")
        seen.add(i)
        row=tree[i]
        if not isinstance(row,list):
            raise ValueError("invalid HGB node")
        if len(row)==1 and _number(row[0]):
            continue
        if not (len(row)==4 and type(row[0]) is int and 0<=row[0]<n and _number(row[1])):
            raise ValueError("invalid HGB split")
        todo.extend(row[2:])
    if len(seen)!=len(tree):
        raise ValueError("unreachable HGB nodes")


def _canonical(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


@dataclass
class MeltRuntime:
    model: dict | None = None

    @classmethod
    def load(cls, path=None):
        p = Path(path or os.environ.get("MEME_MELT_ARTIFACT") or DEFAULT_ARTIFACT)
        try:
            if p.stat().st_size>1_000_000:
                return cls()
            return cls.from_artifact(json.loads(p.read_bytes()))
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
            return cls()

    @classmethod
    def from_artifact(cls, doc):
        if not isinstance(doc,dict):
            raise ValueError("invalid artifact")
        model = {k:v for k,v in doc.items() if k != "payload_sha256"}
        if (doc.get("payload_sha256") != hashlib.sha256(_canonical(model)).hexdigest()
                or model.get("schema") != SCHEMA or model.get("model_version") != VERSION
                or model.get("feature_names") != list(FEATURE_NAMES)
                or model.get("license") != "CC-BY-NC-4.0"):
            raise ValueError("MELT artifact/schema mismatch")
        if not _number(model.get("intercept")) or not isinstance(model.get("trees"),list) or len(model["trees"])!=100:
            raise ValueError("invalid HGB coefficients")
        for tree in model["trees"]:
            _tree_values(tree,len(FEATURE_NAMES))
        lg = model.get("calibrated_logit")
        if lg is not None:
            if (not isinstance(lg,dict) or not _number(lg.get("bias"))
                    or not isinstance(lg.get("coef"),list) or len(lg["coef"]) != len(FEATURE_NAMES)
                    or not all(map(_number,lg["coef"]))):
                raise ValueError("invalid calibrated coefficients")
        return cls(model)

    def predict(self, x):
        if self.model is None or len(x) != len(FEATURE_NAMES) or not all(map(_number,x)):
            raise ValueError("missing model or incompatible features")
        z = self.model["intercept"]
        for tree in self.model["trees"]:
            i=0
            while len(tree[i])>1:
                f, threshold, left, right=tree[i]
                i=left if x[f] <= threshold else right
            z += tree[i][0]
        lg = self.model.get("calibrated_logit")
        p = _sigmoid(lg["bias"] + math.fsum(a*b for a,b in zip(lg["coef"],x))) if lg else None
        return _sigmoid(z),p

    def score_window(self, rows, birth, *, elapsed_s, complete, feature_valid=True):
        base=dict(model_version=VERSION, applicability=APPLICABILITY, raw_score=None,
                  calibrated_prob=None, features=None)
        if type(birth) is not int or birth < 0 or complete is False or feature_valid is False:
            return dict(base,status="insufficient_data",reason="unsupported_or_interrupted_prefix")
        if not _number(elapsed_s) or elapsed_s < 0:
            return dict(base,status="insufficient_data",reason="invalid_window_age")
        if elapsed_s<AGE:
            return dict(base,status="warming_up",reason="need_full_60s_window")
        # A caller must affirm continuity, not confuse null/unknown with true.
        if complete is not True or feature_valid is not True:
            return dict(base,status="insufficient_data",reason="coverage_or_features_unknown")
        x=features_from_rows(rows,birth)
        if x is None:
            return dict(base,status="insufficient_data",reason="native_prefix_features_unavailable")
        base["features"]=dict(zip(FEATURE_NAMES,x))
        if self.model is None:
            return dict(base,status="insufficient_data",reason="local_model_missing")
        hgb, _ = self.predict(x)
        return dict(base,status="provisional",reason="observed_prefix_not_full_chain",
                    raw_score=hgb)


def _folds(groups, meta, labels, plan, epoch):
    """New order-invariant schema, same fixed calendar and maturity rule."""
    folds = {k: [] for k in ("train", "validation", "test")}
    tr,va=(epoch(plan["split"][f"{k}_before_utc"]) for k in ("train","validation"))
    for mint, rows in groups.items():
        birth,migration,_=meta[mint]
        end=birth+AGE
        if migration<=end:
            continue
        key="train" if end<tr else "validation" if end<va else "test"
        if key!="test" and migration+plan["post_migration_label_window_s"]>=(tr if key=="train" else va):
            continue
        # Exact duplicate or conflicting transaction position is not extra volume.
        unique=set(rows)
        if len({(r[7],r[8]) for r in unique}) != len(unique):
            continue
        x=features_from_rows(((r[1],r[4]) for r in unique),birth)
        if x is not None:
            folds[key].append((birth,mint,x,int(labels[mint]=="high")))
    for v in folds.values():
        v.sort(key=lambda r:r[:2])
    return folds


def train_and_verify(data):
    # scikit-learn and PyArrow intentionally excluded from read-only runtime.
    import numpy as np
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss
    from sklearn.preprocessing import StandardScaler
    from .pilot import PLAN, META_SHA, epoch, input_files, load_maps, read_prefixes
    if sklearn.__version__!="1.8.0":
        raise RuntimeError("export uses pinned scikit-learn==1.8.0")
    paths=input_files(data)
    meta,labels=load_maps(paths)
    groups,audit=read_prefixes(paths,meta)
    folds=_folds(groups,meta,labels,PLAN,epoch)
    matrices={k:(np.asarray([r[2] for r in v]),np.asarray([r[3] for r in v])) for k,v in folds.items()}
    for k,(_,y) in matrices.items():
        if len(y)<20 or min(sum(y),len(y)-sum(y))<10:
            raise ValueError(f"{k} too few cases of either class")
    x,y=matrices["train"]
    vx,vy=matrices["validation"]
    h=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,
        l2_regularization=1,learning_rate=.05,random_state=42,early_stopping=False).fit(x,y)
    sc=StandardScaler().fit(x)
    lg=LogisticRegression(max_iter=1000,random_state=42).fit(sc.transform(x),y)
    scale=lg.coef_[0]/sc.scale_
    bias=float(lg.intercept_[0]-scale@sc.mean_)
    cal=LogisticRegression(max_iter=1000,random_state=42,C=1e6).fit(
        lg.decision_function(sc.transform(vx)).reshape(-1,1),vy)
    a=float(cal.coef_[0,0]); b=float(cal.intercept_[0])
    trees=[]
    for ensemble in h._predictors:
        nodes=[]
        for n in ensemble[0].nodes:
            if n["is_categorical"]:
                raise ValueError("categorical split unsupported")
            nodes.append([float(n["value"])] if n["is_leaf"] else
                [int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"])])
        trees.append(nodes)
    model=dict(schema=SCHEMA,model_version=VERSION,feature_names=list(FEATURE_NAMES),
        intercept=float(h._baseline_prediction[0,0]),trees=trees,
        calibrated_logit=None,
        license="CC-BY-NC-4.0",revision=PLAN["revision"],sources={**META_SHA,**PLAN["shards"]})
    doc=dict(model,payload_sha256=hashlib.sha256(_canonical(model)).hexdigest())
    port=MeltRuntime.from_artifact(doc)
    report=dict(records={},parity_max_abs={},raw_transactions=audit["raw_transactions"],
                calibrated_prob_served=False, calibration_protocol="time-forward validation only; not released")
    for k,(xx,yy) in matrices.items():
        hp=h.predict_proba(xx)[:,1]
        uncal=lg.predict_proba(sc.transform(xx))[:,1]
        lp=cal.predict_proba(lg.decision_function(sc.transform(xx)).reshape(-1,1))[:,1]
        portable=np.array([port.predict(row.tolist())[0] for row in xx])
        pl=np.array([_sigmoid(a*bias+b+math.fsum(float(k)*float(v) for k,v in zip(a*scale,row))) for row in xx])
        pe=float(max(np.max(np.abs(portable-hp)),np.max(np.abs(pl-lp))))
        if pe>1e-12:
            raise ValueError(f"{k} numeric parity failed: {pe}")
        report["parity_max_abs"][k]=pe
        report["records"][k]=dict(n=int(len(yy)),high=int(sum(yy)),prevalence=float(yy.mean()),
            hgb_ap=float(average_precision_score(yy,hp)),hgb_brier=float(brier_score_loss(yy,hp)),
            logit_ap=float(average_precision_score(yy,lp)),logit_brier=float(brier_score_loss(yy,lp)),
            logit_uncalibrated_brier=float(brier_score_loss(yy,uncal)))
    return doc,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=DEFAULT_ARTIFACT)
    args=parser.parse_args()
    doc,report=train_and_verify(args.data)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent,mode="wb",delete=False) as f:
        os.chmod(f.name,0o600)
        f.write(_canonical(doc)+b"\n")
    os.replace(f.name,args.output)
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
