"""Read-only UI projection of existing model heads; no policy or orders."""
from model import K
from oracle import H, features, np


def comparison_frame(mint, t, profiles, agents):
    """Both packs must have used the same target prefix at the same tick."""
    first = profiles['20']['features']
    if first is None or first != profiles['100']['features']:
        return None
    outputs = {}
    for key, rec in profiles.items():
        pred = rec['prediction']
        if pred is None:
            return None
        f = pred['multi']
        outputs[key] = dict(
            entry=pred['entry'][0], fill=f[3*K+1], lots=agents[int(key)].sizes,
            horizons=H, action=rec['action'],
            grid=[[f[i], f[K+i], f[2*K+i]] for i in range(K)],
        )
    return dict(mint=mint, t=t, models=outputs)


def fixture(agents):
    """Synthetic price stream and real bundled weights. No account is advanced."""
    mint = 'Локальный пример (не mint)'
    t0 = 1760000000
    rows, points = [], []
    for i in range(50):
        x = 33 + i*.12 + .7*np.sin(i*.27)
        y = 33*1_000_000_000/x
        row = (t0+i, 'wallet-%d' % (i%9), i%5 != 3, .15+(i%6)*.1, x, y)
        rows.append(row)
        p = x/y*1e9
        points.append([row[0],p,p,p,p,row[3]])
    t = rows[-1][0]
    X = features(rows,t)
    prof = {}
    for key, a in agents.items():
        pred, entry = a.nets.forecast(np.asarray([X],dtype='f'))
        prof[str(key)] = dict(features=X,action='—',
                              prediction=dict(multi=pred[0].tolist(),entry=entry[0].tolist()))
    return dict(focus=mint,t=t,last=t,points=points,comparison=comparison_frame(mint,t,prof,agents),
                preview_models=True,trades=len(rows),status='Локальный пример',note='Без демозаявок')
