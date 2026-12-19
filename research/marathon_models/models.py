"""Frozen algorithms. No model sees anything outside strictly prior market bins."""
from __future__ import annotations

import warnings
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import (ARDRegression, BayesianRidge, ElasticNet, HuberRegressor, Lasso,
                                  LinearRegression, QuantileRegressor, Ridge)
from sklearn.mixture import GaussianMixture
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer
from sklearn.tree import DecisionTreeRegressor

HEADS = ("conditional_priced_fraction", "conditional_exit_availability", "joint_adverse_cash_usd")
LIMIT = 16


def sequence(rows):
    out = np.zeros((len(rows), LIMIT, 7), np.float32)
    for i, row in enumerate(rows):
        if any(t >= row.decision_time for t in row.step_times):
            raise ValueError("archive same-second/later feature")
        if len(set(row.step_times)) != len(row.step_times):
            raise ValueError("duplicate feature seconds")
        for t, s in zip(row.step_times, row.steps, strict=True):
            lag = row.decision_time - t
            if len(s) != 7:
                raise ValueError("unrecognized market feature schema")
            if 1 <= lag <= LIMIT:
                out[i, -lag] = s
    if not np.all(np.isfinite(out)):
        raise ValueError("nonfinite market feature")
    if not set(np.unique(out[:, :, 6])).issubset({0., 1.}):
        raise ValueError("occupied flag is not boolean")
    if np.any(np.any(out[:, :, :6] != 0, axis=-1) & (out[:, :, 6] == 0)):
        raise ValueError("missing bins must not contain data")
    return out


def summarized(seq):
    # First/last real observations and average variability among present bins.
    occ = seq[:, :, 6] > 0
    count = occ.sum(axis=1)
    n = len(seq)
    b = np.arange(n)
    first, last = occ.argmax(axis=1), LIMIT-1-occ[:,::-1].argmax(axis=1)
    # Missing bins are distinguishable from ordinary zero-flow; pooled moments use occupancy.
    x = seq[:, :, :6]
    avg = x.sum(axis=1)/np.maximum(1, count)[:, None]
    var = np.maximum(0, (x*x).sum(axis=1)/np.maximum(1, count)[:, None]-avg*avg)
    l, f = x[b, last], x[b, first]
    l[count==0] = 0; f[count==0] = 0
    return np.c_[l, avg, np.sqrt(var), l-f, count, seq[:, -4:, 6].sum(axis=1)]


def prior_depth(row):
    # Last occupied strict-prior log1p reserve; never use original serialized
    # row.depth_sol which may be from the decision-time bucket.
    for t, s in reversed(tuple(zip(row.step_times, row.steps, strict=True))):
        if t < row.decision_time and s[6]:
            if 0 <= s[5] < 30:
                return float(np.expm1(s[5]))
            return None
    return None


def state_tape(seq):
    occ = seq[:, :, 6] > 0
    frac = seq[:, :, 2]
    states = np.where(~occ, 0, np.where(frac < .35, 1, np.where(frac > .65, 3, 2)))
    return states[:, -2:]


def binned_states(seq):
    summary = summarized(seq)
    volume = np.expm1(np.clip(seq[:, :, 1], 0, 20)).sum(1)
    pressure = summary[:, 2]
    depth = np.expm1(np.clip(summary[:, 5], 0, 20))
    return np.array([np.searchsorted([33., 45.], depth),
                     np.searchsorted([1., 4., 12.], volume),
                     np.searchsorted([.35, .65], pressure)]).T


class Constant:
    def fit(self, x, y):
        self.value = float(y.mean())
        return self

    def predict(self, x):
        return np.full(len(x), self.value)


class SoftMixture:
    def __init__(self, seed):
        self.cluster = GaussianMixture(8, covariance_type="diag", reg_covar=.03, max_iter=40, random_state=seed)

    def fit(self, x, y):
        r = self.cluster.fit(x).predict_proba(x)
        self.mu = (r.T @ y + 20*y.mean())/(r.sum(0)+20)
        return self

    def predict(self, x):
        return self.cluster.predict_proba(x) @ self.mu


class Pooling:
    """Hierarchically shrink regime means toward increasingly coarse parents."""
    def fit(self, x, y):
        self.tables = [{} for _ in range(x.shape[1])]
        self.prior = float(y.mean())
        for row, obs in zip(x, y, strict=True):
            for i, table in enumerate(self.tables):
                k = tuple(row[:i+1])
                n, total = table.get(k, (0, 0.))
                table[k] = (n+1, total+float(obs))
        return self

    def predict(self, x):
        def row_prediction(row):
            prior = self.prior
            for i, table in enumerate(self.tables):
                n, total = table.get(tuple(row[:i+1]), (0, 0.))
                prior = (total+35*prior)/(n+35)
            return prior
        return np.array([row_prediction(r) for r in x])


def bins(y, q=(.2,.4,.6,.8)):
    cls = np.searchsorted(np.unique(np.quantile(y,q)), y, side="left")
    codes = np.unique(cls)
    return np.searchsorted(codes, cls), np.array([y[cls==k].mean() for k in codes])


class Trellis:
    """Fixed order-2 tape state, Dirichlet-smoothed terminal outcome transition."""
    def fit(self, x, y):
        target, self.means = bins(y, (.25,.5,.75))
        self.base = np.bincount(target, minlength=len(self.means))/len(y)
        self.one = np.zeros((4,len(self.means)))
        self.two = np.zeros((4,4,len(self.means)))
        np.add.at(self.one, (x[:,1], target), 1)
        np.add.at(self.two, (x[:,0], x[:,1], target), 1)
        p1 = self.one + 20*self.base
        p1 /= p1.sum(axis=1, keepdims=True)
        p2 = self.two + 30*p1[None,:,:]
        self.p = p2/p2.sum(axis=2,keepdims=True)
        return self

    def predict(self, x):
        return self.p[x[:,0],x[:,1]] @ self.means


class OrdinalBayes:
    """Discretize response in July; infer conditional means via class posteriors."""
    def fit(self, x, y):
        target, self.means = bins(y)
        self.model = GaussianNB(var_smoothing=.04).fit(x, target)
        return self

    def predict(self, x):
        return self.model.predict_proba(x) @ self.means[self.model.classes_]


def isotonic_state(seq):
    summary = summarized(seq)
    # Fixed scalar: recent signed volume plus bounded market movement.
    v = np.expm1(np.clip(seq[:, -5:, 1],0,18))
    volume_signed = (v*(2*seq[:,-5:,2]-1)).sum(1)/np.maximum(1., v.sum(1))
    return np.clip(volume_signed + np.tanh(summary[:, 22]), -2., 2.)


def convolutions(seq, seed):
    rng = np.random.default_rng(seed)
    x = np.concatenate((seq[:,:,:4], seq[:,:,5:]),axis=2)
    x = np.clip(x,0.,10.)
    cols=[]
    for i in range(40):
        width, dilation = (2,3,5)[i%3], (1,2)[i%2]
        window = (width-1)*dilation+1
        z = np.lib.stride_tricks.sliding_window_view(x, window, axis=1)[...,::dilation]
        taps = rng.normal(size=(x.shape[2],width))
        taps -= taps.mean(axis=1,keepdims=True)
        taps /= np.maximum(1e-8, np.linalg.norm(taps))
        response = np.einsum("ntcw,cw->nt", z, taps, optimize=True) + rng.uniform(-.7,.7)
        observed = np.lib.stride_tricks.sliding_window_view(seq[:,:,6],window,axis=1)[...,::dilation].any(-1)
        cols.extend((np.max(np.where(observed,response,-50.),axis=1).clip(-20,20),
                     ((response>0)&observed).sum(1)/np.maximum(observed.sum(1),1)))
    return np.array(cols).T


def _factory(name, seed):
    return {
        "constant_mean": lambda: Constant(),
        "ols": LinearRegression,
        "ridge": lambda: Ridge(alpha=24),
        "lasso": lambda: Lasso(alpha=.008,max_iter=400),
        "elastic_net": lambda: ElasticNet(alpha=.012,l1_ratio=.40,max_iter=400),
        "huber": lambda: HuberRegressor(epsilon=1.35,alpha=1.,max_iter=120),
        "lad": lambda: QuantileRegressor(quantile=.5,alpha=.02,solver="highs"),
        "bayes_ridge": lambda: BayesianRidge(max_iter=100),
        "ard": lambda: ARDRegression(max_iter=100,threshold_lambda=1000),
        "pls": lambda: PLSRegression(n_components=6,max_iter=200),
        "pcr": lambda: make_pipeline(PCA(n_components=10,random_state=seed), Ridge(alpha=8)),
        "spline_gam": lambda: make_pipeline(SplineTransformer(n_knots=5,degree=3,include_bias=False), Ridge(alpha=12.)),
        "quadratic": lambda: make_pipeline(PolynomialFeatures(degree=2,include_bias=False), Ridge(alpha=180)),
        "cart": lambda: DecisionTreeRegressor(max_depth=7,min_samples_leaf=65,random_state=seed),
        "random_forest": lambda: RandomForestRegressor(n_estimators=64,min_samples_leaf=50,max_features=.65,n_jobs=1,random_state=seed),
        "extra_trees": lambda: ExtraTreesRegressor(n_estimators=64,min_samples_leaf=45,max_features=.75,n_jobs=1,random_state=seed),
        "hist_boost": lambda: HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=15,min_samples_leaf=60,learning_rate=.06,l2_regularization=1.5,early_stopping=False,random_state=seed),
        "adaboost_r2": lambda: AdaBoostRegressor(estimator=DecisionTreeRegressor(max_depth=4,min_samples_leaf=70,random_state=seed),n_estimators=52,learning_rate=.06,loss="linear",random_state=seed),
        "knn": lambda: KNeighborsRegressor(n_neighbors=100,weights="distance",n_jobs=1),
        "nystrom_krr": lambda: make_pipeline(Nystroem(gamma=.12,n_components=256,random_state=seed), Ridge(alpha=8)),
        "gaussian_mixture": lambda: SoftMixture(seed),
        "hierarchical_bins": Pooling,
        "markov_state2": Trellis,
        "isotonic": lambda: IsotonicRegression(out_of_bounds="clip"),
        "mlp": lambda: MLPRegressor(hidden_layer_sizes=(24,12),alpha=.3,learning_rate_init=.003,batch_size=256,max_iter=45,random_state=seed,early_stopping=False),
        "random_temporal_conv": lambda: Ridge(alpha=70),
        "ordinal_gaussian_nb": OrdinalBayes
    }[name]()


def standardize(train, other):
    center = train.mean(0)
    width = np.maximum(train.std(0),1e-7)
    return np.clip((train-center)/width,-10,10), np.clip((other-center)/width,-10,10)


def representations(name, train, other, seed):
    if name=="hierarchical_bins": return binned_states(train),binned_states(other)
    if name=="markov_state2": return state_tape(train),state_tape(other)
    if name=="isotonic": return isotonic_state(train),isotonic_state(other)
    if name=="random_temporal_conv": return standardize(convolutions(train,seed),convolutions(other,seed))
    return standardize(summarized(train),summarized(other))


def predictions(name, train, y, other, seed):
    if name.startswith("torch_"):
        from .nn import fit_predict
        return fit_predict(name,train,y,other,seed), []
    x, xe = representations(name,train,other,seed)
    preds, warns = [], []
    for j in range(len(HEADS)):
        observed = np.isfinite(y[:,j])
        if observed.sum() < 30:
            raise ValueError("insufficient label support")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", category=ConvergenceWarning)
            model = _factory(name, seed + j)
            model.fit(x[observed], y[observed,j])
            p = np.asarray(model.predict(xe)).reshape(-1)
        preds.append(p)
        warns.extend(f"{HEADS[j]}: {w.category.__name__}" for w in caught)
    p = np.stack(preds,axis=1)
    p[:,1] = p[:,1].clip(0,1)
    return p,warns
