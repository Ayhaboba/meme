"""Read-only adapter between settled 1-second market observations and the volatility model."""
from collections import deque


def empty(reason, state='unavailable'):
    return {'state': state, 'reason': reason, 'window_s': 32, 'horizon_s': 5}


def model():
    try:
        from research.cryptomamba_ssm import Forecast
        return Forecast.load()
    except (ImportError, OSError, ValueError, TypeError, KeyError, OverflowError):
        return None


class LiveVolatility:
    """One explicit mint; never forward-fill a gap in connection or mix venues."""
    def __init__(self, mint, predictor=None):
        self.mint = mint
        self.predictor = (predictor if predictor is not None else model()) if mint else None
        self.rows = deque(maxlen=32)
        self.reset()

    def reset(self, *, connected_at=None):
        self.rows.clear()
        # The second containing the handshake is only a partial observation.
        self.start = connected_at + 1 if connected_at is not None else None
        self.last = None

    def step(self, t, bar=None, *, online=False, valid_venue=True, now=None):
        if not self.mint:
            return empty('Для подсчёта выбери один токен: --mint АДРЕС.')
        if not online or self.start is None:
            self.reset()
            return empty('Нет непрерывной подписки. После подключения окно собирается заново.', 'stale')
        if not valid_venue:
            self.reset(connected_at=t)
            return empty('Модель наблюдений обучена на кривой Pump.fun/SOL, не на PumpSwap.')
        if now is not None and not 0 <= now - t < 3:
            return empty('Секунда рынка обработана с опозданием; прогноз не обновлён.', 'stale')
        if self.last is not None and t != self.last + 1:
            self.reset(connected_at=t)
        if t < self.start:
            return empty('Ждём первую полную секунду после подключения.', 'warmup')
        self.last = t
        while self.rows and self.rows[0][0] <= t - 32:
            self.rows.popleft()
        if bar is not None and bar[0] == t:
            self.rows.append(bar)
        if self.predictor is None:
            return empty('Локальные параметры CryptoMamba-SSM не загрузились.')
        elapsed = t - self.start + 1
        if elapsed < 32:
            return {**empty('После подключения нужны 32 завершённые секунды.', 'warmup'),
                    'elapsed_s': elapsed, 'observed_bins': len(self.rows), 'asof': t}
        return self.predictor.evaluate(t, list(self.rows))


def archive_volatility(chart, predictor=None):
    """First admissible point of this movie, chosen only by prefix availability."""
    predictor = predictor if predictor is not None else model()
    if predictor is None or not chart or not chart.get('series'):
        return empty('Не удалось загрузить модель или рыночный пример.')
    points = chart['series']
    start = chart['start']
    cursor = 0
    rows = deque(maxlen=32)
    for t in range(start, min(chart['default_end'], start + 300)):
        while cursor < len(points) and points[cursor][0] <= t:
            rows.append(points[cursor])
            cursor += 1
        if t < start + 31:
            continue
        while rows and rows[0][0] <= t - 32:
            rows.popleft()
        value = predictor.evaluate(t, list(rows))
        if value.get('state') == 'ok':
            return {**value, 'mint': chart['mint']}
    return empty('В показанном участке нет подходящего 32-секундного окна.', 'warmup')
