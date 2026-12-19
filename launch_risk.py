"""Descriptive launch observations. Never an order input or a rug classifier."""
import base64
import math
import struct
from collections import defaultdict

from research.causal_clock.live import complete_trace
from research.sol_provenance.prove_quote import PUMP, WSOL, ZERO, key, ALPHABET

WINDOW = 60
MAX_TRADES = 20000
CREATE_TAG = bytes.fromhex("1b72a94ddeeb6376")
DISCLAIMER = "Подписка не гарантирует, что получены все сделки."
SOURCE = "Pump.fun/SOL: события программы, как получены подпиской"


def _encode(data):
    number = int.from_bytes(data, "big")
    buf = []
    while number:
        number, ch = divmod(number, 58)
        buf.append(ALPHABET[ch])
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + "".join(reversed(buf))


def _create(logs, mint, t):
    """Pinned Pump IDL e244b35… CreateEvent; unsupported layouts are unknown."""
    if not complete_trace(logs):
        return None
    stack, candidates = [], []
    for line in logs:
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "Program":
            if parts[2] == "invoke":
                stack.append(parts[1])
            elif parts[2] in ("success", "failed:") and stack:
                stack.pop()
        if not stack or stack[-1] != PUMP or not line.startswith("Program data: "):
            continue
        try:
            raw = base64.b64decode(line[14:], validate=True)
            if raw[:8] != CREATE_TAG:
                continue
            offset = 8
            for _ in range(3):  # name, symbol, URI
                count = struct.unpack_from("<I", raw, offset)[0]
                offset += 4 + count
            # 4 keys + i64 + 4 u64 + token program + 2 bool + quote mint + suffix.
            if len(raw) != offset + 252 or raw[offset+200] > 1 or raw[offset+201] > 1:
                continue
            if _encode(raw[offset:offset+32]) != mint:
                continue
            if _encode(raw[offset+202:offset+234]) not in (ZERO, WSOL):
                continue
            creator = _encode(raw[offset+96:offset+128])
            ts, = struct.unpack_from("<q", raw, offset+128)
            # If receipt is old or appears before launch, do not claim initial coverage.
            if creator != ZERO and 0 <= t-ts <= 2:
                candidates.append((ts, creator))
        except (ValueError, struct.error):
            continue
    return candidates[0] if len(candidates) == 1 else None


def signal(id_, value=None, detail=None, *, status=None):
    return {"id": id_, "status": status or ("observed" if value is not None else "unknown"),
            "value": value, "detail": detail}


def _unknown(archive=False):
    return [
        signal("creator_sale", detail="Нет доказанного события продажи от адреса создателя в окне."),
        signal("buyer_roles", detail="Нет доступной сверки адресов покупки."),
        signal("same_slot", detail="Недостаточно данных о слоте и подписях."),
        signal("holder_concentration", detail="Нет сверенного снимка запасов владельцев. Объём покупок не заменяет запас."),
        signal("early_exit", detail="Нет сопоставленных ранних покупок и более поздних продаж."),
        signal("funding", detail="Общий источник финансирования не проверяется."),
        signal("reputation", detail="История и личности кошельков не устанавливались."),
        signal("survival20", detail="Будущий срок жизни не оценён."),
    ]


def _frame(mint, status, kind, start, end, t, rows, signals, source, *,
           gap=False, archive=False):
    n = len(rows)
    buy = [item for item in rows if item[1] is True]
    sell = [item for item in rows if item[1] is False]

    def amount(data):
        return round(sum(item[2] for item in data), 9) if data else None

    bins = []
    for offset in range(0, WINDOW, 10):
        sub = [item for item in rows if start+offset <= item[0] < start+offset+10]
        bins.append(dict(offset_s=offset, observed_seconds=len({x[0] for x in sub}),
                         volume_sol=amount(sub),
                         buy_sol=amount([x for x in sub if x[1] is True]),
                         sell_sol=amount([x for x in sub if x[1] is False])))
    totals = dict(trades=sum(item[3] for item in rows) if n else None,
                  buy_count=len(buy) if buy else None, sell_count=len(sell) if sell else None,
                  volume_sol=amount(rows), buy_sol=amount(buy), sell_sol=amount(sell),
                  active_seconds=len({x[0] for x in rows}),
                  first_half_sol=amount([x for x in rows if x[0]<start+30]),
                  second_half_sol=amount([x for x in rows if x[0]>=start+30]))
    return dict(status=status, mint=mint, window_kind=kind, window_start=start, window_end=end,
                asof=t, elapsed_s=min(WINDOW,max(0,t-start+1)) if start is not None and type(t) is int else 0,
                totals=totals, signals=signals, source=source, bins=bins,
                gap=gap, directional=not archive, coverage_note=DISCLAIMER)


class LaunchRisk:
    def __init__(self, mint):
        self.mint = mint
        self.reset()

    def reset(self, *, connected_at=None):
        self.connected_at = connected_at
        self.start = self.creator = None
        self.kind = "observation"
        self.trades = []
        self.seen = set()
        self.overflow = False

    def ingest(self, t, signature, slot, native_rows=(), logs=()):
        """Only target rows already vetted by feed.trades' explicit native quote check."""
        if (not self.mint or self.connected_at is None or type(t) is not int
                or t <= self.connected_at or not isinstance(signature,str)
                or not 1 <= len(signature) <= 128 or signature in self.seen):
            return
        if self.start is not None and (t < self.start or t >= self.start+WINDOW):
            return
        if (not isinstance(logs,(tuple,list)) or not all(isinstance(s,str) for s in logs)
                or not complete_trace(logs)):
            return
        if len(self.seen) >= MAX_TRADES or len(self.trades)>=MAX_TRADES:
            self.overflow=True
            return
        initial = self.start is None
        creation = _create(logs,self.mint,t) if initial else None
        if creation:
            self.start,self.creator=creation
            # Beginning before an observed create is distinct from merely joining an existing mint.
            self.kind = "launch" if self.start > self.connected_at else "observation"
            if self.kind != "launch":
                self.start=t
        for mint, tick in native_rows:
            if mint != self.mint or len(tick)!=6:
                continue
            sec, actor, buy, amount, _, _ = tick
            if (sec!=t or not key(actor) or actor==ZERO or type(buy) is not bool
                    or type(amount) not in (int,float) or not math.isfinite(amount) or amount<=0):
                continue
            if self.start is None:
                self.start=t
            self.trades.append((t,buy,amount,1,actor,slot if type(slot) is int and slot>=0 else None,signature))
            if len(self.trades)>=MAX_TRADES:
                self.overflow=True
                break
        if self.start is not None:
            self.seen.add(signature)

    def snapshot(self,t,*,online=False,valid_venue=True):
        if not self.mint or not valid_venue:
            return _frame(self.mint,"unavailable","observation",None,None,t,[],_unknown(),SOURCE)
        if not online or self.connected_at is None:
            return _frame(self.mint,"stale","observation",None,None,t,[],_unknown(),SOURCE,gap=True)
        if self.start is None or type(t) is not int or t<self.start:
            return _frame(self.mint,"waiting","observation",None,None,t,[],_unknown(),SOURCE)
        rows=[row for row in self.trades if self.start<=row[0]<=min(t,self.start+WINDOW-1)]
        buys={row[4] for row in rows if row[1]}
        early = {}
        for sec,side,_,_,actor,slot,_ in rows:
            if side and sec < self.start+10 and slot is not None:
                by_sec=early.setdefault(actor,{})
                by_sec[sec]=min(slot,by_sec.get(sec,slot))
        exits={row[4] for row in rows if not row[1] and row[5] is not None
               and any(row[0]>sec and row[5]>slot for sec,slot in early.get(row[4],{}).items())}
        slots=defaultdict(set)
        for _,side,_,_,_,slot,signature in rows:
            if side and slot is not None:
                slots[slot].add(signature)
        creator_count=sum(1 for row in rows if not row[1] and row[4]==self.creator)
        detected={s["id"]:s for s in _unknown()}
        if creator_count:
            detected["creator_sale"]=signal("creator_sale",creator_count,
                "Продажи от адреса пользователя события, совпавшего с создателем из CreateEvent. Не независимая финализация и не вывод средств из пула.")
        if buys:
            detected["buyer_roles"]=signal("buyer_roles",len(buys),
                "Разные адреса пользователя программы в наблюдаемых покупках; это не подтверждённые владельцы и не разные люди.")
        multipacks=sum(len(s)>1 for s in slots.values())
        if slots:
            detected["same_slot"]=signal("same_slot",multipacks,
                "Слоты с несколькими наблюдавшимися подписями покупок. Совпадение не доказывает координацию.")
        if exits:
            detected["early_exit"]=signal("early_exit",len(exits),
                "Адреса пользователя, купившие в первые 10 с окна и продавшие в более поздних секунде приёма и слоте. Не доказательство полной ликвидации.")
        state="ready" if t>=self.start+WINDOW-1 else "collecting"
        frame=_frame(self.mint,state,self.kind,self.start,self.start+WINDOW,t,rows,list(detected.values()),SOURCE)
        if self.overflow:
            frame["coverage_note"] += " Ограничение объёма записи достигнуто; итог неполон."
        return frame


def archive_risk(chart):
    """Real chart aggregates only. Do not recover buy/sell or launch from OHLC."""
    if not chart or not key(chart.get("mint")) or type(chart.get("start")) is not int:
        return _frame(None,"unavailable","archive",None,None,None,[],_unknown(archive=True),
                      "Архив не загружен",archive=True)
    start=chart["start"]
    rows=[]
    for bar in chart.get("series",()):
        if (not isinstance(bar,(list,tuple)) or len(bar)<7 or type(bar[0]) is not int
                or not start<=bar[0]<start+WINDOW or type(bar[6]) is not int or bar[6]<1
                or type(bar[5]) not in (int,float) or not math.isfinite(bar[5]) or bar[5]<0):
            continue
        rows.append((bar[0],None,bar[5],bar[6]))
    frame=_frame(chart["mint"],"ready" if rows else "waiting","archive",start,start+WINDOW,
                 start+WINDOW-1,rows,_unknown(archive=True),chart.get("source","Рыночный архив"),archive=True)
    frame["coverage_note"]="Реальный архивный отрезок, не доказанная первая минута с запуска; в OHLC нет сторон и ролей."
    return frame
