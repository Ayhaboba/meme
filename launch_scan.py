"""Bounded read-only Pump.fun launch census on the existing subscription."""
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
import base64
import math
import struct

from launch_risk import CREATE_TAG, LaunchRisk, WINDOW, _encode
from research.causal_clock.live import complete_trace
from research.sol_provenance.prove_quote import PUMP, WSOL, ZERO, key

TTL = 600
CAPACITY = 96
PER_MINT_LIMIT = 1024
TOKEN_PROGRAMS = {
    "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA",
    "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb",
}
DATA = "Program data: "
TRADE_TAG = bytes.fromhex("bddb7fd34ee661ee")
COMPLETE_TAG = bytes.fromhex("5f72619cd42e9808")
MIGRATE_TAG = bytes.fromhex("bde95db95c94ea94")
PFX = {tag: DATA + base64.b64encode(tag).decode()[:10]
       for tag in (CREATE_TAG, TRADE_TAG, COMPLETE_TAG, MIGRATE_TAG)}
SOURCE = "Локальные наблюдения Pump.fun/SOL (время получения)"


def program_data(logs):
    """Yield only stack-attributed log prefixes; valid results also require complete_trace."""
    stack = []
    for index, line in enumerate(logs):
        if not isinstance(line, str) or line == "Log truncated":
            break
        if line.startswith("Program "):
            parts = line.split()
            if len(parts) >= 3 and parts[2] == "invoke":
                if parts[3:] != [f"[{len(stack)+1}]"]:
                    break
                stack.append(parts[1])
            elif len(parts) >= 3 and parts[2] in ("success", "failed:"):
                if not stack or stack.pop() != parts[1] or parts[2] == "failed:":
                    break
        if not stack or stack[-1] != PUMP or not line.startswith(tuple(PFX.values())):
            continue
        try:
            raw = base64.b64decode(line[len(DATA):], validate=True)
        except ValueError:
            continue
        if raw[:8] in PFX:
            yield index, raw


def creation(raw, t):
    """Exact current CreateEvent; no legacy guess (Pump IDL e244b35…/idl/pump.json)."""
    try:
        offset = 8
        for _ in range(3):
            size, = struct.unpack_from("<I", raw, offset)
            offset += 4 + size
        if len(raw) != offset + 252 or any(raw[offset + n] > 1 for n in (200, 201, 250)):
            return
        mint = _encode(raw[offset:offset+32])
        curve = _encode(raw[offset+32:offset+64])
        creator = _encode(raw[offset+96:offset+128])
        ts, = struct.unpack_from("<q", raw, offset+128)
        token_program = _encode(raw[offset+168:offset+200])
        quote = _encode(raw[offset+202:offset+234])
        if (ZERO in (mint, curve, creator) or len({mint, curve, creator}) != 3
                or token_program not in TOKEN_PROGRAMS or quote not in (ZERO, WSOL)
                or not 0 <= t - ts <= 2):
            return
        return mint, creator, ts
    except (ValueError, struct.error):
        return


def scored_swap(raw, t):
    """Read chain-second and signed native quote, not the reserve-derived price."""
    try:
        _, amount, qty, side, _, ts = struct.unpack_from("<32sQQB32sq", raw, 8)
        name_size, = struct.unpack_from("<I", raw, 258)
        after_name = 262 + name_size
        holders_size, = struct.unpack_from("<I", raw, after_name+33)
        quote_pos = after_name + 37 + 34 * holders_size
        # 32-byte quote mint plus eight u64 fields in the pinned current layout.
        if (len(raw) != quote_pos + 96 or raw[225] > 1 or raw[after_name] > 1
                or side not in (0, 1) or not amount or not qty or not 0 <= t - ts <= 3
                or _encode(raw[quote_pos:quote_pos+32]) not in (ZERO, WSOL)):
            return
        quote_amount, = struct.unpack_from("<Q", raw, quote_pos+32)
        # Native SOL quote must not contradict the legacy native amount.
        if quote_amount != amount:
            return
        return ts, (-amount if side else amount)/1e9
    except (ValueError, struct.error, IndexError):
        return


@dataclass
class Entry:
    risk: LaunchRisk
    launch_time: int
    created_sig: str
    slot: int
    interrupted: bool = False
    interrupt_at: int | None = None
    frozen: dict | None = None
    seen: set = field(default_factory=set)
    feature_seen: set = field(default_factory=set)
    feature_rows: list = field(default_factory=list)
    feature_valid: bool = True
    research_score: dict | None = None
    recorded: bool = False


class LaunchScan:
    """No additional subscriptions/RPC calls and no connection to execution or models."""
    def __init__(self, *, commitment="confirmed", capacity=CAPACITY, ttl_s=TTL,
                 per_mint_limit=PER_MINT_LIMIT, target=None, scorer=None, record=None):
        if not 1 <= capacity <= 512 or ttl_s < WINDOW or not 1 <= per_mint_limit <= PER_MINT_LIMIT:
            raise ValueError("invalid bounded launch scanner configuration")
        if commitment not in {"confirmed", "finalized"}:
            raise ValueError("unsupported Solana commitment")
        self.commitment = commitment
        self.target, self.scorer, self.record = target, scorer, record
        self.record_errors = self.unattributed_invalid_notices = 0
        self.capacity, self.ttl_s, self.per_mint_limit = capacity, ttl_s, per_mint_limit
        self.entries = OrderedDict()
        self.connected_at = self.last_tick = None
        self.ever_connected = False
        self.ignored_capacity = self.expired = self.interruptions = 0

    def _interrupt(self, stop=None):
        for entry in self.entries.values():
            if entry.frozen is None and (stop is None or entry.risk.start + WINDOW > stop):
                if not entry.interrupted:
                    self.interruptions += 1
                    entry.interrupt_at = stop if stop is not None else entry.risk.start
                entry.interrupted = True

    def connect(self, t):
        if type(t) is not int:
            return
        if self.connected_at is not None:
            self._interrupt()
        self.connected_at = t
        self.last_tick = None
        self.ever_connected = True

    def disconnect(self):
        stop = None if self.last_tick is None else self.last_tick + 1
        self._interrupt(stop)
        self.connected_at = self.last_tick = None

    def _expire(self, t):
        while self.entries:
            mint, entry = next(iter(self.entries.items()))
            if t - entry.risk.start < self.ttl_s:
                break
            self.entries.pop(mint)
            self.expired += 1

    def packet(self, signature, slot, t, logs, *, native_rows=(), successful=True):
        if (self.connected_at is None or successful is not True or type(t) is not int
                or t <= self.connected_at or type(slot) is not int or slot < 0
                or not isinstance(signature, str) or not 1 <= len(signature) <= 128
                or not isinstance(logs, (tuple, list))):
            return
        if self.last_tick is not None and t <= self.last_tick:
            return                      # no late backfill or same-tick mutation
        possible_create = any(isinstance(line, str) and line.startswith(PFX[CREATE_TAG])
                              for line in logs)
        candidate_rows = defaultdict(list)
        for mint, tick in native_rows:
            if (mint not in self.entries and not possible_create) or len(tick) != 6:
                continue
            sec, actor, side, amount, _, _ = tick
            if (sec == t and key(actor) and actor != ZERO and type(side) is bool
                    and type(amount) in (float, int) and math.isfinite(amount) and amount > 0):
                candidate_rows[mint].append((t, side, amount, 1, actor, slot, signature))
        needs_features = self.scorer is not None and (possible_create or any(
            entry.research_score is None and not entry.interrupted
            for entry in self.entries.values()))
        if not possible_create and not candidate_rows and not needs_features:
            return
        if not all(isinstance(line, str) for line in logs) or not complete_trace(logs):
            if needs_features:
                # A non-complete global packet cannot be assigned to every mint. Mark
                # explicitly visible tracked mints and disclose unattributed notices.
                visible_mints = {_encode(raw[8:40]) for _, raw in program_data(logs)
                                 if raw[:8] == TRADE_TAG and len(raw) >= 40}
                matched = (candidate_rows.keys() | visible_mints) & self.entries.keys()
                if matched:
                    for mint in matched:
                        if self.entries[mint].research_score is None:
                            self.entries[mint].feature_valid = False
                else:
                    self.unattributed_invalid_notices += 1
            return
        self._expire(t)
        events = list(program_data(logs)) if possible_create or needs_features else ()
        if possible_create:
            births = [born for _, raw in events if raw[:8] == CREATE_TAG
                      and (born := creation(raw, t)) and (self.target is None or born[0] == self.target)]
            if len({mint for mint, _, _ in births}) != len(births):
                return
            for mint, creator, launch_time in births:
                if launch_time <= self.connected_at or mint in self.entries:
                    continue
                if len(self.entries) >= self.capacity:
                    self.ignored_capacity += 1
                    continue
                risk = LaunchRisk(mint)
                risk.reset(connected_at=self.connected_at)
                # Full 60 receipt seconds since the creation notice, never backdated.
                risk.start, risk.creator, risk.kind = t, creator, "launch"
                self.entries[mint] = Entry(risk, launch_time, signature, slot)
        if needs_features:
            for index, raw in events:
                if raw[:8] == CREATE_TAG:
                    continue
                mint_offset = 8 if raw[:8] == TRADE_TAG else 40
                if len(raw) < mint_offset + 32:
                    continue
                entry = self.entries.get(_encode(raw[mint_offset:mint_offset+32]))
                if (entry is None or entry.interrupted or entry.research_score is not None
                        or not entry.risk.start <= t < entry.risk.start + WINDOW):
                    continue
                if raw[:8] in (COMPLETE_TAG, MIGRATE_TAG):
                    entry.feature_valid = False
                    continue
                event_id = (signature, index)
                if event_id in entry.feature_seen:
                    continue
                if len(entry.feature_rows) >= self.per_mint_limit:
                    entry.feature_valid = False
                    continue
                row = scored_swap(raw, t)
                if row is None:
                    entry.feature_valid = False
                elif entry.launch_time <= row[0] < entry.launch_time+WINDOW:
                    entry.feature_seen.add(event_id)
                    entry.feature_rows.append(row)
        for mint, items in candidate_rows.items():
            entry = self.entries.get(mint)
            if (entry is None or entry.interrupted or entry.frozen is not None or signature in entry.seen
                    or not entry.risk.start <= t < entry.risk.start + WINDOW):
                continue
            room = self.per_mint_limit - len(entry.risk.trades)
            if len(items) > room:
                entry.risk.overflow = True
            if room:
                entry.risk.trades.extend(items[:room])
                entry.seen.add(signature)

    def _research_score(self, entry, t, state, detail):
        if entry.research_score is not None:
            return entry.research_score
        if self.scorer is None:
            return dict(status="unavailable", raw_score=None, calibrated_prob=None,
                        feature_version=None, features=None, model_version=None,
                        reason="Локальный исследовательский скоринг не подключён.")
        if t < entry.risk.start + WINDOW - 1 and not entry.interrupted:
            return dict(status="warming_up", raw_score=None, calibrated_prob=None, features=None,
                        model_version=None, reason="Идёт сбор первой минуты.")
        result = self.scorer.score_window(entry.feature_rows, entry.launch_time,
            elapsed_s=detail["elapsed_s"], complete=state == "ready",
            feature_valid=entry.feature_valid)
        entry.research_score = result
        if self.record is not None and not entry.recorded:
            entry.recorded = True
            try:
                self.record(dict(mint=entry.risk.mint, launch_time=entry.launch_time,
                    observation_start=entry.risk.start, window_seconds=detail["elapsed_s"],
                    distinct_observed_seconds=detail["totals"]["active_seconds"],
                    missing_slots=None, missing_events=None,
                    commitment=self.commitment, window_state=state, **result))
            except OSError:
                self.record_errors += 1
        return result

    def snapshot(self, t):
        if type(t) is not int:
            t = self.last_tick
        if t is not None:
            if self.connected_at is not None and self.last_tick is not None and t > self.last_tick + 1:
                self._interrupt(self.last_tick + 1)
            if self.connected_at is not None and (self.last_tick is None or t >= self.last_tick):
                self.last_tick = t
            self._expire(t)
        rows = []
        for mint, entry in reversed(self.entries.items()):
            start = entry.risk.start
            if t is None or t < start:
                continue
            ready = t >= start + WINDOW - 1
            if entry.frozen is None:
                last = min(t, start + WINDOW - 1)
                if entry.interrupt_at is not None:
                    last = max(start, min(last, entry.interrupt_at - 1))
                detail = entry.risk.snapshot(last, online=True)
                detail["source"] = SOURCE
                if entry.interrupted:
                    detail["status"], detail["gap"] = "incomplete", True
                    detail["coverage_note"] += " Окно прервано; итог не завершён."
                elif entry.risk.overflow:
                    detail["status"] = "incomplete"
                if ready or entry.interrupted:
                    entry.frozen = detail
            else:
                detail = entry.frozen
            totals = detail["totals"]
            state = ("incomplete" if entry.interrupted or entry.risk.overflow
                     else "ready" if ready else "collecting")
            research_score = self._research_score(entry, t, state, detail)
            rows.append(dict(mint=mint, started_at=start, launch_time=entry.launch_time,
                             age_s=t-start, state=state, buys=totals["buy_count"],
                             sells=totals["sell_count"], volume_sol=totals["volume_sol"],
                             observed_seconds=totals["active_seconds"], score=research_score.get("raw_score"),
                             raw_score=research_score.get("raw_score"),
                             calibrated_prob=research_score.get("calibrated_prob"),
                             research_score=research_score, detail=detail))
        state = ("online" if self.connected_at is not None else "disconnected"
                 if self.ever_connected else "waiting")
        return dict(state=state, commitment=self.commitment, window_s=WINDOW,
                    ttl_s=self.ttl_s, capacity=self.capacity, ignored_capacity=self.ignored_capacity,
                    expired=self.expired, interruptions=self.interruptions, record_errors=self.record_errors,
                    unattributed_invalid_notices=self.unattributed_invalid_notices, rows=rows,
                    score_status=("provisional" if any(row["score"] is not None for row in rows) else "unavailable"), source=SOURCE,
                    coverage_note="Только замеченные запуски; полнота и независимая финализация не проверены.")
