"""Read-only CryptoMamba-SSM adaptation for observed volatility, never orders."""
import json
import math
from pathlib import Path

import numpy as np

WINDOW, MIN_BINS, MAX_AGE = 32, 6, 3
HORIZONS = (3, 5, 10)
WIDTH, N_FEATURES, REGIMES = 8, 6, 3
ARTIFACT = Path(__file__).with_name('weights.json')
SCHEMA = 'observed-hilo-vol-ssm-v1'


def decode_bar(row):
    t, _, _, hi, lo, volume = row[:6]
    if type(t) is not int or not all(math.isfinite(x) for x in (hi, lo, volume)):
        raise ValueError('invalid bar')
    if not (hi >= lo > 0 and volume >= 0):
        raise ValueError('invalid range or volume')
    return t, (math.log(hi) + math.log(lo)) * .5, math.log(hi) - math.log(lo), volume


def window(t, bars):
    """Just completed same-source seconds. Absent bins are explicit, not fabricated bars."""
    decoded = {}
    lo = t - WINDOW + 1
    for row in bars:
        if len(row) < 6 or type(row[0]) is not int:
            raise ValueError('invalid bar timestamp')
        if not lo <= row[0] <= t:
            continue
        stamp, p, r, v = decode_bar(row)
        if stamp in decoded:
            raise ValueError('two bars for one second')
        decoded[stamp] = p, r, v
    count, latest = len(decoded), max(decoded, default=None)
    if count < MIN_BINS:
        return None, count, latest, 'Недостаточно наблюдений: нужно не менее 6 секунд со сделками за последние 32 секунды.'
    if t-latest > MAX_AGE:
        return None, count, latest, 'Последнее наблюдение старше 3 секунд.'
    x = np.zeros((WINDOW, N_FEATURES), dtype=np.float32)
    previous = None
    v2, decay = 0., .94
    for j, stamp in enumerate(range(lo, t + 1)):
        prior = math.sqrt(v2)
        r = 0.
        if stamp in decoded:
            p, spread, volume = decoded[stamp]
            if previous is not None:
                p0, stamp0 = previous
                r = min(3., max(-3., p-p0)) / math.sqrt(stamp-stamp0)
                v2 = decay * v2 + (1.-decay) * r*r
            previous = p, stamp
            x[j] = r, min(spread, 3.), min(math.log1p(volume), 6.), 1., prior, 1.
        else:
            x[j, 4] = prior
        x[j, 5] = math.sqrt(v2)
    return x, count, latest, None


def _softmax(x, dim=-1):
    y = np.exp(x - np.max(x, axis=dim, keepdims=True))
    return y / np.sum(y, axis=dim, keepdims=True)


def _sig(x):
    return 1. / (1. + np.exp(-np.clip(x, -40, 40)))


def _softplus(x):
    return np.logaddexp(x, 0.)


def multiscale(x):
    c = np.vstack((np.zeros((1, N_FEATURES), dtype=x.dtype), np.cumsum(x, axis=0)))
    t = np.arange(1, WINDOW + 1)
    return [(c[t] - c[np.maximum(t-s, 0)]) / np.minimum(t, s)[:, None] for s in (1, 4, 16)]


def infer(x, w):
    normalized = np.clip((x - w['mean']) / w['std'], -10, 10)
    scales = multiscale(normalized)
    branches = np.stack([np.tanh(v @ w['scale_w'][i] + w['scale_b'][i]) for i,v in enumerate(scales)], axis=1)
    weights = _softmax(normalized @ w['fusion_w'] + w['fusion_b'])
    z = np.sum(branches * weights[:,:,None], axis=1)
    ctx = np.column_stack((z, normalized[:,[4, 1, 3]]))
    pos, neg, C, delta = np.split(ctx @ w['select_w'] + w['select_b'], 4, axis=-1)
    Bp, Bn, C, delta = _sig(pos), _sig(neg), _sig(C), _softplus(delta)
    regime = _softmax(z @ w['regime_w'] + w['regime_b'])
    rates = _softplus(w['base_rate'] + regime @ w['regime_rate']) + .01
    drive = np.tanh(z @ w['input_w'] + w['input_b'] + normalized[:,[0]] * w['signed_w'])
    decay = np.exp(-rates * delta)
    state = np.zeros(WIDTH)
    h = []
    for a,bp,bn,c,u in zip(decay,Bp,Bn,C,drive):
        state = a*state + (1-a)*(bp*np.maximum(u, 0) + bn*np.minimum(u, 0))
        h.append(c*state + .15*u)
    h = np.asarray(h)
    a = np.column_stack((h,normalized[:,4]))[-8:]
    score = (a[-1] @ w['q_w']) @ (a @ w['k_w']).T / math.sqrt(WIDTH)
    score += _softplus(w['similarity']) * np.exp(-.5 * (a[-1, -1]-a[:,-1])**2)
    context = _softmax(score) @ (h[-8:] @ w['v_w'])
    enhanced = h[-1] + _sig(w['gate']) * np.tanh(np.r_[h[-1],context] @ w['context_w'])
    mu,sigma = np.split(enhanced @ w['output_w'] + w['output_b'], 2)
    return mu,np.clip(sigma,-5,3)


SHAPES = dict(mean=(N_FEATURES,),std=(N_FEATURES,),scale_w=(3,N_FEATURES,WIDTH),scale_b=(3,WIDTH),
              fusion_w=(N_FEATURES,3),fusion_b=(3,),select_w=(WIDTH+3,4*WIDTH),select_b=(4*WIDTH,),
              regime_w=(WIDTH,REGIMES),regime_b=(REGIMES,),base_rate=(WIDTH,),regime_rate=(REGIMES,WIDTH),
              input_w=(WIDTH,WIDTH),input_b=(WIDTH,),signed_w=(WIDTH,),
              q_w=(WIDTH+1,WIDTH),k_w=(WIDTH+1,WIDTH),v_w=(WIDTH,WIDTH),similarity=(),gate=(),
              context_w=(2*WIDTH,WIDTH),output_w=(WIDTH,2*len(HORIZONS)),output_b=(2*len(HORIZONS),))


class Forecast:
    def __init__(self, weights):
        self.weights = weights

    @classmethod
    def load(cls, path=ARTIFACT):
        with open(path, encoding='utf8') as file:
            data = json.load(file)
        if data['schema'] != SCHEMA or set(data['weights']) != set(SHAPES):
            raise ValueError('incompatible volatility model')
        w = {k:np.asarray(v,dtype=np.float64) for k,v in data['weights'].items()}
        if any(v.shape != SHAPES[k] or not np.isfinite(v).all() for k,v in w.items()) or np.min(w['std']) <= 0:
            raise ValueError('invalid volatility model parameters')
        return cls(w)

    def evaluate(self, t, candles):
        if type(t) is not int:
            raise ValueError('decision second must be integer')
        output = dict(asof=t, window_s=WINDOW, horizon_s=5, state='warmup')
        try:
            x,count,last,reason = window(t, candles)
        except (ValueError,TypeError,OverflowError):
            return dict(output,state='unavailable',reason='Некорректные наблюдения.')
        output.update(observed_bins=count,last_obs=last)
        if reason:
            return dict(output,state='stale' if count>=MIN_BINS else 'warmup',reason=reason)
        mu,logvar = infer(x,self.weights)
        z = np.exp(np.clip(mu,math.log(.0005),math.log(10.))) - .0005
        points = {str(h):max(0.,float(y*100.)) for h,y in zip(HORIZONS,z)}
        return dict(output,state='ok',reason=None,volatility_pct=points['5'],
                    ewma_pct=float(100.*math.sqrt(5.)*x[-1,5]), horizons=points)
