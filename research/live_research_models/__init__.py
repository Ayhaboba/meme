"""Read-only archival AdaBoost.R2 and OLS shadow forecasts.

No network, no account API, and no fit at runtime. Live feed is not assumed to
be feature-equivalent to the pinned archive.
"""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

MODEL_FILE = Path(__file__).with_name('archive_model.json')
MODEL_SHA256 = 'fc0d62697dd90f9cce97ec55140e491f851f6c8d392b6079242615b0debc4d22'
CHART_FILE = Path(__file__).with_name('archive_chart.json')
CHART_SHA256 = '88aaa36058505fc1e4d4f2674f9f6d7dd5bd9f7d8a941b9d9feac4359abcf945'


def load_chart():
    try:
        raw = CHART_FILE.read_bytes()
        if sha256(raw).hexdigest() != CHART_SHA256:
            return None
        chart = json.loads(raw)
        if chart.get('schema') == 'meme.archive_chart.v1':
            return chart
    except (OSError,ValueError):
        return None


LIVE_BLOCKER = ('Нет доказанной полноты 15-секундного окна и порядка '
                'сделок внутри секунды; архивные признаки не воспроизводятся '
                'на текущем потоке. Прогноз не рассчитан.')
META = {
    'ada_r2': dict(name='AdaBoost.R2', horizon_s=5, lot_usd=.75,
                   metric_label='Вероятность появления архивной цены выхода',
                   target_label='При условии моделируемого входа; не вероятность исполнения.',
                   unit='probability'),
    'ols': dict(name='OLS', horizon_s=5, lot_usd=37.5,
                metric_label='Оценка чистого результата при выходе с ценой',
                target_label='Условная архивная оценка с расходами; не фактический P&L.',
                unit='usd'),
}


def tree_predict(tree, row):
    i=0
    while tree['left'][i] != -1:
        feature = tree['feature'][i]
        i=(tree['left'][i] if row[feature] <= tree['threshold'][i]
           else tree['right'][i])
    return tree['value'][i]


def ada_predict(model, row):
    # sklearn regression trees cast input to float32 before comparison.
    row=np.asarray(row,dtype=np.float32)
    values=np.asarray([tree_predict(tree,row) for tree in model['trees']])
    weight=np.asarray(model['weights'])
    order=np.argsort(values)
    cs=np.cumsum(weight[order])
    i=(cs >= .5*cs[-1]).argmax()
    return float(np.clip(values[order[i]],0.,1.))


def output(model, X, name):
    s=np.clip((np.asarray(X,dtype=np.float64) - model['center'])/model['width'],-10.,10.)
    if name == 'ada_r2':
        return ada_predict(model,s)
    return [float(s @ np.asarray(h['coef']) + h['intercept']) for h in model['heads']]


class ResearchModels:
    def __init__(self, artifact=None):
        self.artifact = artifact

    @classmethod
    def load(cls):
        try:
            raw=MODEL_FILE.read_bytes()
            if sha256(raw).hexdigest()!=MODEL_SHA256:
                return cls()
            artifact=json.loads(raw)
            if artifact.get('schema') != 'meme.archived-readonly-forecast.v1':
                return cls()
            return cls(artifact)
        except (OSError,ValueError):
            return cls()

    def evaluate(self, rows=None, t=None):
        """Refuse schema substitution, even if quote rows exist."""
        return {key:dict(meta,state='unsupported',scope='live',reason=LIVE_BLOCKER,
                         artifact_status='verified' if self.artifact is not None else 'unavailable')
                for key,meta in META.items()}

    def archive_example(self, summary=None, example_id="oct15-late-first-common"):
        if self.artifact is None:
            return {key:dict(meta,state='unsupported',scope='archive_replay',
                             reason='Архивный снимок отсутствует или не прошёл проверку целостности.')
                    for key,meta in META.items()}
        x=self.artifact['example_summary'] if summary is None else summary
        ada=output(self.artifact['ada_r2'],x,'ada_r2')
        priced,availability,stress=output(self.artifact['ols'],x,'ols')
        common=dict(state='ok',scope='archive_replay',example_id=example_id)
        return {
            'ada_r2': dict(META['ada_r2'],**common,prediction=ada),
            'ols': dict(META['ols'],**common,prediction=priced*META['ols']['lot_usd'],
                        joint_stress_usd=stress),
        }
