"""Loopback-only read adapter for one trusted local meme JSONL journal."""
import argparse
import hmac
import json
import math
import re
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

IDENTITY = re.compile(r"[1-9A-HJ-NP-Za-km-z]{32,44}\Z")
SESSION_ID = re.compile(r"[a-f0-9]{32}\Z")
AUTH = re.compile(r"[a-f0-9]{64}\Z")
MAX_LINE = 512 * 1024
MAX_BATCH = 32
MAX_TRADES = 2000


KINDS = {
    'SIGNAL': 'decision', 'EXIT_REQUEST': 'request', 'BUY': 'paper_fill',
    'SELL': 'paper_fill', 'UNKNOWN': 'outcome_unknown', 'CANCEL': 'cancelled',
    'HOLD': 'decision', 'WAIT': 'decision',
}
PROOF_REQUIRED = {'SIGNAL', 'BUY', 'SELL'}


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def clock_summary(raw):
    if not isinstance(raw, dict) or raw.get('schema') != 1:
        return None
    get_count = lambda k: raw[k] if type(raw.get(k)) is int and raw[k] >= 0 else None
    reject = raw.get('rejected')
    reasons = {k: v for k, v in reject.items()
               if isinstance(k,str) and re.fullmatch(r'[a-z_]{1,60}',k)
               and type(v) is int and v >= 0} if isinstance(reject,dict) else {}
    return dict(schema=1, observed=get_count('observed'), admitted=get_count('admitted'),
                rejected=reasons, details_omitted=get_count('details_omitted'))


def summarize_trades(trades):
    out=[]
    for trade in trades:
        if not isinstance(trade,(list,tuple)) or len(trade)!=6:
            continue
        received_s, _actor, buy, amount_sol, reserve_sol, reserve_tokens = trade
        if not all(map(finite,(received_s,amount_sol,reserve_sol,reserve_tokens))) or type(buy) is not bool:
            continue
        if received_s < 0 or amount_sol < 0 or reserve_sol <= 0 or reserve_tokens <= 0:
            continue
        price=reserve_sol/reserve_tokens
        if not math.isfinite(price):
            continue
        out.append(dict(received_s=received_s, side='buy' if buy else 'sell', amount_sol=amount_sol,
                        virtual_reserve_sol=reserve_sol,virtual_reserve_tokens=reserve_tokens,
                        marginal_sol_per_token=price,source='meme:pumpfun_curve:admitted',
                        price_type='curve_reserve_ratio_not_fill'))
    return out


def current_events(at, mint, model, proof):
    entries=model.get('events')
    if not isinstance(entries,list):
        return []
    out=[]
    seen=set()
    for entry in entries[:24]:
        if not isinstance(entry,list) or len(entry)!=4:
            continue
        t, kind, event_mint, _ = entry
        if type(t) is not int or t!=at or not isinstance(kind,str) or kind not in KINDS or kind=='WAIT' or event_mint!=mint or kind in seen:
            continue
        if kind in PROOF_REQUIRED and not proof:
            continue
        out.append(dict(kind=kind, class_=KINDS[kind], t=t, source='meme:paper_model'))
        seen.add(kind)
    # This agent records a fresh WAIT by a same-tick selected opportunity, not an events[] item.
    selection=model.get('selected')
    if (proof and not out and model.get('action')=='WAIT' and isinstance(selection,dict)
        and selection.get('t')==at and selection.get('mint')==mint):
        out.append(dict(kind='WAIT',class_=KINDS['WAIT'],t=at,source='meme:paper_model'))
    return out


def read_records(path, cursor, session):
    with path.open('rb') as stream:
        raw = stream.readline(MAX_LINE + 1)
        if not raw.endswith(b'\n') or len(raw) > MAX_LINE:
            raise ValueError('incomplete or oversized session header')
        head = json.loads(raw)
        first = stream.tell()
        expected = head.get('session_id', '')
        mint = head.get('mint', '')
        if head.get('type') != 'session' or not SESSION_ID.fullmatch(expected) or not IDENTITY.fullmatch(mint):
            raise ValueError('not a meme single-mint journal')
        if session and session != expected:
            raise ValueError('session changed; unlink before using a new one')
        stream.seek(0, 2)
        end = stream.tell()
        pos = cursor or first
        if not first <= pos <= end or (cursor and not session):
            raise ValueError('invalid cursor')
        stream.seek(pos - 1)
        if stream.read(1) != b'\n':
            raise ValueError('cursor not at a record boundary')
        result = []
        scan_to = pos
        for _ in range(MAX_BATCH):
            raw = stream.readline(MAX_LINE + 1)
            if len(raw) > MAX_LINE:
                raise ValueError('oversized journal row; not skipped')
            if not raw.endswith(b'\n'):
                break
            row = json.loads(raw)
            scan_to = stream.tell()
            if row.get('type') != 'tick':
                continue
            at, written = row.get('t'), row.get('recorded_ns')
            if type(at) is not int or type(written) is not int:
                raise ValueError('invalid tick time')
            # Keep action/predictions only for one active profile. Do not copy model features,
            # wallet addresses from elsewhere, arbitrary strings or operational diagnostics.
            profile = (row.get('config') or {}).get('profile')
            if type(profile) is not int or profile not in (20, 100):
                raise ValueError('invalid journal profile')
            model = (row.get('profiles') or {}).get(str(profile)) or {}
            trades = row.get('trades') or []
            if not isinstance(trades, list) or len(trades) > MAX_TRADES:
                raise ValueError('invalid or oversized admitted rows')
            clock = clock_summary(row.get('curve_clock'))
            proven = bool(clock and trades and clock['admitted'] == len(trades) and
                          clock['observed'] is not None and clock['observed'] >= len(trades))
            clean_trades = summarize_trades(trades) if proven else []
            if len(clean_trades) != len(trades):  # incomplete authoritative input is not a usable tick
                clean_trades = []
            events = current_events(at, mint, model, bool(proven and clean_trades))
            result.append(dict(sequence=scan_to, t=at, recorded_ms=written // 1_000_000,
                               profile=profile, events=events, trades=clean_trades, curve_clock=clock,
                               market_status='admitted' if clean_trades else 'no_proven_quote'))
        return dict(version=1, session=expected, mint=mint, cursor=scan_to, rows=result,
                    more=scan_to < end and len(result) == MAX_BATCH)


def handler(path, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_GET(self):
            if self.headers.get('Host') != f'127.0.0.1:{port}':
                self.send_error(403)
                return
            # A normal website must not be able to read the bridge even if it runs on loopback.
            origin = self.headers.get('Origin')
            if (origin and not re.fullmatch(r'(?:moz|chrome)-extension://[a-z0-9-]+', origin)
                or not hmac.compare_digest(self.headers.get('Authorization', ''), 'Bearer ' + token)):
                self.send_error(403)
                return
            try:
                url = urlsplit(self.path)
                params = parse_qs(url.query, strict_parsing=True)
                if (url.path != '/journal/v1' or set(params) - {'cursor', 'session'}
                    or any(len(x) != 1 for x in params.values())):
                    self.send_error(404)
                    return
                raw = params.get('cursor', ['0'])[0]
                session = params.get('session', [''])[0]
                if not re.fullmatch(r'\d{1,15}', raw) or (session and not SESSION_ID.fullmatch(session)):
                    raise ValueError('invalid input')
                payload = json.dumps(read_records(path, int(raw), session),
                                     allow_nan=False, separators=(',', ':')).encode()
            except (ValueError, OSError, TypeError, AttributeError):
                self.send_error(409, 'Journal unavailable or incompatible')
                return
            if len(payload) > 4 * 1024 * 1024:
                self.send_error(413, 'Journal response too large')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', type=Path)
    args = parser.parse_args()
    path = args.journal.resolve(strict=True)
    state = read_records(path, 0, '')
    token = secrets.token_hex(32)
    port = 17651
    with ThreadingHTTPServer(('127.0.0.1', port), handler(path, token, port)) as server:
        print(f"MINT: {state['mint']}\nКод сессии: {token}\nОжидание на 127.0.0.1:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
