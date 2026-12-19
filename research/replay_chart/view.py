"""Accessible static HTML/SVG: explicit price axis and a separate event lane."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
import math
from pathlib import Path

RUS = {"decision": "Решение", "buy": "Покупка", "sell": "Продажа", "unknown": "Выход неизвестен",
       "timeout": "Срок истёк", "gap": "Разрыв", "quote": "Котировка",
       "signal": "Сигнал входа", "wait_decision": "WAIT / прочее"}
COLOR = {"decision": "#bf97ff", "buy": "#61e1b3", "sell": "#ffac74", "unknown": "#f8d472",
         "timeout": "#9ba9c0", "gap": "#9ba9c0", "quote": "#71c8ff",
         "signal": "#bf97ff", "wait_decision": "#a7b3c7"}
ROLE = {"modeled_deadline": "модельный дедлайн", "modeled_decision_clock": "момент решения модели",
        "source_event": "отметка источника"}
REASON = {"attempt":"Сигнал входа", "wait":"Пропустить вход", "blocked_unresolved":"Слот занят: выход неизвестен",
          "modeled_entry":"Демопокупка", "modeled_exit":"Демопродажа", "marginal_observation":"Наблюдаемая котировка",
          "entry_window_closed_no_observation":"Вход не исполнен: нет котировки к сроку",
          "exit_window_ended_no_price_lot_still_locked":"Нет цены выхода; позиция остаётся занята"}


def lane_kind(row):
    if row["kind"] == "decision":
        return "signal" if row["reason"] == "attempt" else "wait_decision"
    return row["kind"]
CLOCK = {"archive_proxy": ("Архивный прокси", "Время архива, UTC",
                           "Часы архива не показывают, когда бот получил или проверил котировку."),
         "synthetic": ("Синтетический пример", "Модельное время",
                       "Данные вымышлены для проверки интерфейса. Это не торговый результат.")}
POLICY = {"candidate": "Кандидат", "wait": "WAIT", "random": "Случайный контроль"}


def h(text):
    return escape(str(text), quote=True)


def num(value):
    return "—" if value is None else format(value, ".7g")


def fmt_time(t, t0, synthetic, short=False):
    if synthetic:
        return f"t+{t - t0} с" if t >= t0 else f"t−{t0 - t} с"
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S" if short else "%Y-%m-%d %H:%M:%S")


def svg_symbol(kind, x, y, tip, *, size=6):
    x, y, s = float(x), float(y), size
    color = COLOR[kind]
    if kind == "buy":
        glyph = f'<path d="M{x:.2f} {y-s:.2f}l{s} {2*s}h{-2*s}Z"/>'
    elif kind == "sell":
        glyph = f'<path d="M{x:.2f} {y+s:.2f}l{s} {-2*s}h{-2*s}Z"/>'
    elif kind in ("decision","signal","wait_decision"):
        glyph = f'<path d="M{x:.2f} {y-s:.2f}l{s} {s} {-s} {s} {-s} {-s}Z"/>'
    elif kind in ("unknown", "timeout"):
        glyph = f'<path fill="none" stroke="{color}" stroke-width="2.6" d="M{x-s:.2f} {y-s:.2f}l{2*s} {2*s}m{-2*s} 0l{2*s} {-2*s}"/>'
    else:
        glyph = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{s}"/>'
    return f'<g data-kind="{kind}" fill="{color}" aria-label="{h(tip)}"><title>{h(tip)}</title>{glyph}</g>'


def plot(rows, t0, t1, scale, unit, synthetic, compact=False):
    L, R, width = (82, 400, 412) if compact else (132, 1000, 1024)
    top, bottom = 24, 202
    mode = "narrow" if compact else "wide"
    lo_t, hi_t = t0, t1
    if lo_t == hi_t:
        lo_t, hi_t = max(0, t0-1), min(253402300799, t1+1)
    def x(t):
        return L + (R-L)*(t-lo_t)/(hi_t-lo_t)
    marginals, lanes, execs, gap_s = defaultdict(set), defaultdict(list), defaultdict(list), set()
    for r in rows:
        t, k = r["time_s"], r["kind"]
        if k == "quote":
            marginals[t].add(r["value"] * scale)
        else:
            lanes[(t, lane_kind(r))].append(r)
            if k == "gap":
                gap_s.add(t)
            v = r.get("effective_value")
            if k in ("buy", "sell") and v is not None:
                execs[(t, k, v*scale)].append(r)
    vals = [v for vs in marginals.values() for v in vs] + [v for t, k, v in execs]
    out = [f'<svg class="chart-{mode}" role="img" aria-labelledby="graph-title-{mode} graph-desc-{mode}" viewBox="0 0 {width} 444">',
           f'<title id="graph-title-{mode}">Котировки, цены лота и события на отдельных дорожках</title>',
           f'<desc id="graph-desc-{mode}">Цена есть только у наблюдаемой котировки или исполнения с явной ценой; неизвестное событие не нарисовано на ценовой оси.</desc>']
    if vals:
        vmin, vmax = min(vals), max(vals)
        span = vmax-vmin or vmax*.04 or 1e-12
        lo, hi = max(0, vmin-.12*span), vmax+.12*span
        if not math.isfinite(hi):
            hi = vmax
        if hi <= lo:
            lo, hi = 0, vmax
        def y(v):
            return bottom-(bottom-top)*(v-lo)/(hi-lo)
        for i in range(5):
            sy = top + (bottom-top)*i/4
            v = lo + (hi-lo)*((4-i)/4)
            out.append(f'<path class="grid" d="M{L} {sy}H{R}"/><text class="tick" x="{L-12}" y="{sy+4:.2f}" text-anchor="end">{h(num(v))}</text>')
    else:
        out.append(f'<rect class="empty" x="{L}" y="{top}" width="{R-L}" height="{bottom-top}"/><text x="{(R+L)//2}" y="106" text-anchor="middle" class="emptylabel">Цен для этого выбора нет</text>')
    out.append('<g class="quote-layer">')
    prev = None
    for t, prices in sorted(marginals.items()):
        xx = x(t)
        low, high = min(prices), max(prices)
        unique = low == high
        if unique and prev is not None and t-prev[0] == 1 and not ({t, prev[0]} & gap_s):
            out.append(f'<path class="adjacent" d="M{x(prev[0]):.2f} {y(prev[1]):.2f}L{xx:.2f} {y(low):.2f}"/>')
        if not unique:
            tip = f"{fmt_time(t,t0,synthetic)} · {len(prices)} разных котировок за секунду, порядок неизвестен · {num(low)}…{num(high)} {unit}"
            out.append(f'<g class="range" aria-label="{h(tip)}"><title>{h(tip)}</title><path d="M{xx:.2f} {y(low):.2f}V{y(high):.2f}"/></g>')
        for v in (low,) if unique else (low, high):
            out.append(svg_symbol("quote", xx, y(v), f"{fmt_time(t,t0,synthetic)} · котировка {num(v)} {unit}", size=3))
        prev = (t, low) if unique else None
    out.append('</g><g class="exec-layer">')
    for (t, k, v), group in sorted(execs.items()):
        out.append(svg_symbol(k, x(t), y(v), f"{RUS[k]} · цена лота {num(v)} {unit} · событий: {len(group)}"))
    out.append('</g>')
    for t in sorted(gap_s):
        out.append(f'<path class="gapline" d="M{x(t):.2f} {top}V{bottom}"><title>Явный разрыв из журнала</title></path>')
    lane_y = {"signal": 239, "wait_decision": 265, "buy": 291, "sell": 317, "unknown": 343, "timeout": 369, "gap": 395}
    compact_names = {"signal":"Сигнал", "wait_decision":"WAIT", "unknown":"Нет цены", "timeout":"Тайм-аут"}
    for k, yy in lane_y.items():
        name = compact_names.get(k, RUS[k]) if compact else RUS[k]
        out.append(f'<text class="tick" x="{L-12}" y="{yy+4}" text-anchor="end">{h(name)}</text><path class="grid" d="M{L} {yy}H{R}"/>')
    for (t, k), group in sorted(lanes.items()):
        xx, yy = x(t), lane_y[k]
        tip = f"{RUS[k]} · {fmt_time(t,t0,synthetic)} · событий: {len(group)} · {group[0]['reason']}"
        out.append(svg_symbol(k, xx, yy, tip, size=5))
        if len(group) > 1:
            out.append(f'<text class="multi" x="{min(xx+7,R-10):.2f}" y="{yy-5}">{len(group)}</text>')
    n_ticks = 2 if compact else 4
    ticks = sorted({lo_t + round((hi_t-lo_t)*n/n_ticks) for n in range(n_ticks+1)})
    for t in ticks:
        label = fmt_time(t,t0,synthetic,short=hi_t-lo_t<86400)
        anchor = "start" if t == ticks[0] else ("end" if t == ticks[-1] else "middle")
        out.append(f'<text class="tick" x="{x(t):.2f}" y="427" text-anchor="{anchor}">{h(label)}</text>')
    return "".join(out) + "</svg>"


def render(rows):
    r0 = rows[0]
    t0, t1 = r0["time_s"], rows[-1]["time_s"]
    synthetic = r0["tier"] == "synthetic"
    tier, clock, caveat = CLOCK[r0["tier"]]
    mint, policy = r0["mint"], POLICY[r0["policy"]]
    c = Counter(r["kind"] for r in rows)
    # Choose the display unit solely from priced observations; no market-cap/supply assumptions.
    v = [p for r in rows for p in (r["value"], r.get("effective_value")) if p is not None]
    scale = 1e9 if v and max(v) < 1e-4 else 1
    unit = "nSOL/токен" if scale != 1 else "SOL/токен"
    note = "1 nSOL = 0,000000001 SOL" if scale != 1 else "1 токен, без пересчёта в USD"
    price = plot(rows, t0, t1, scale, unit, synthetic) + plot(rows, t0, t1, scale, unit, synthetic, compact=True)
    css = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")
    metrics = [("Сигналы входа", sum(lane_kind(r) == "signal" for r in rows), "signal"), ("Покупки", c["buy"], "buy"),
               ("Продажи", c["sell"], "sell"), ("Неизвестные выходы", c["unknown"], "unknown")]
    cards = "".join(f'<div class="metric"><span><i style="background:{COLOR[k]}"></i>{h(title)}</span><strong>{count}</strong></div>' for title,count,k in metrics)
    nofee = sum(r["kind"] in ("buy","sell") and r.get("effective_value") is None for r in rows)
    window = fmt_time(t0,t0,synthetic) + " → " + fmt_time(t1,t0,synthetic)
    # Show up to 200 rows, prioritizing decisions and outcomes. Preserve original tie order.
    selected_ix = set([i for i,r in enumerate(rows) if r["kind"] != "quote"][:200])
    for i in range(len(rows)):
        if len(selected_ix) >= 200:
            break
        selected_ix.add(i)
    body = []
    for i,r in enumerate(rows):
        if i not in selected_ix:
            continue
        k, t = r["kind"], r["time_s"]
        role = h(ROLE.get(r.get("time_role"), r.get("time_role") or "роль часов не указана"))
        marginal = None if r["value"] is None else r["value"]*scale
        effective = None if r.get("effective_value") is None else r["effective_value"]*scale
        who = h(r["opportunity_id"])
        body.append(f'<tr><td class="mono">{h(fmt_time(t,t0,synthetic))}<small>{role}</small></td><td><span class="tag" style="color:{COLOR[k]}">{h(RUS[k])}</span></td><td class="numeric">{num(marginal)}</td><td class="numeric">{num(effective)}</td><td class="wrap">{h(REASON.get(r["reason"],r["reason"]))}<small>{who}</small></td></tr>')
    priced_execs = sum(r["kind"] in ("buy","sell") for r in rows)-nofee
    yinfo = ('Цена лота известна для ' + str(priced_execs) + ' из ' + str(priced_execs+nofee) +
             ' демоисполнений.' + (' У остальных отмечено событие без цены лота.' if nofee else ''))
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="dark"><title>Повтор · журнал решений</title><style>{css}</style></head>
<body><main><header><span class="brand">CENTED <b>/</b> REPLAY</span><span class="badge">{h(tier)}</span></header>
<p class="eyebrow">01 / ИССЛЕДОВАНИЕ МОМЕНТА ВХОДА</p><h1>График токена</h1>
<p class="sub">От решения до исполнения, на одной временной шкале.</p><div class="id">Mint <code>{h(mint)}</code></div>
<div class="metrics">{cards}</div><section class="panel"><div class="panelhead"><div><p class="eyebrow">02 / ЛЕНТА</p><h2>{h(policy)} <em>· {h(clock)}</em></h2></div><div class="units"><b>{unit}</b><span>{note}</span></div></div>
<p class="window">{h(window)}{"" if synthetic else " UTC"}</p>
<div class="controls"><input id="show-q" type="checkbox" checked><label for="show-q">Котировки</label><input id="show-e" type="checkbox" checked><label for="show-e">Цены лота</label><div class="viewport" tabindex="0" aria-label="График цены и отдельные дорожки действий">{price}</div></div>
<p class="caption">Точки сверху: наблюдаемая цена; треугольники сверху: только явно указанная цена лота. Дорожки снизу фиксируют само событие, не цену. Сигнал входа — решение «попытаться», не исполненная покупка. Покупки и продажи смоделированы, не отправлены в сеть. Линия соединяет только однозначные котировки соседних секунд; пустое место само по себе не доказывает сбой.</p>
</section><aside><b>{h(caveat)}</b> {h(yinfo)} Пропуск, истечение срока и неизвестный выход не считаются продажей за ноль.</aside>
<section class="panel log"><p class="eyebrow">03 / ИСХОДНЫЕ СОБЫТИЯ</p><h2>Журнал <em>· показано {len(body)} из {len(rows)}</em></h2><p class="caption">Сначала включаем решения и исходы, затем котировки. Строки с одной отметкой времени не подтверждают порядок внутри секунды. Все цены: {unit}.</p>
<div class="scroll"><table><thead><tr><th>Время</th><th>Событие</th><th>Котировка</th><th>Цена лота</th><th>Причина / возможность</th></tr></thead><tbody>{"".join(body)}</tbody></table></div></section>
<footer>Локальный отчёт · без сети и кошелька · не доходность счёта</footer></main></body></html>"""
