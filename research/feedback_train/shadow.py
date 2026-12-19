#!/usr/bin/env python3
"""Prospective independent WAIT paper trials; needs a trusted same-clock event producer."""
import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

if __package__:
    from .feedback import NS, Invalid, digest, encoded, finite, require, strict_json
else:
    from feedback import NS, Invalid, digest, encoded, finite, require, strict_json

SCHEMA = 'meme-wait-shadow-v1'
POLICY = dict(size_usd=.75, sol_usd=57.75, protocol_fee=.0125, fixed_sol=.00013, slip=.0025,
              entry_delay_ns=NS, entry_window_ns=NS, hold_ns=15*NS, exit_delay_ns=NS,
              exit_window_ns=2*NS, quote_max_age_ns=NS, max_pending=1)

REJECTED = frozenset(('gap_at_decision', 'late_at_ingress', 'capacity_blocked'))


def word(value):
    return isinstance(value, str) and 1 <= len(value) <= 128 and value.isascii() and all(c.isprintable() for c in value)


def sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def positive_int(value):
    return type(value) is int and 0 < value < 2**63


def purchase(policy, x, y):
    spend = (policy['size_usd']/policy['sol_usd']-policy['fixed_sol'])/(1+policy['protocol_fee'])
    return y*spend/(x+spend)*(1-policy['slip'])


def proceeds(policy, qty, x, y):
    value = x*qty/(y+qty)*(1-policy['protocol_fee'])*(1-policy['slip'])
    return max(0., (value-policy['fixed_sol'])*policy['sol_usd'])


class Shadow:
    def __init__(self, path, clock_id):
        require(word(clock_id), 'invalid stream clock id')
        self.clock_id = clock_id
        existing = Path(path).exists()
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        root = encoded({'schema': SCHEMA, 'clock_id': clock_id, 'policy': POLICY})
        if existing:
            try:
                tables = {r[0] for r in self.db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                require(tables == {'metadata','events','quotes','trials'}, 'not a v1 shadow database; untouched')
                row = self.db.execute("SELECT v FROM metadata WHERE k='scheme'").fetchone()
                require(row is not None and row[0] == root, 'existing DB belongs to a different stream, schema or paper policy')
            except BaseException:
                self.db.close()
                raise
            return
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS metadata (k TEXT PRIMARY KEY, v TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS events (
            id TEXT PRIMARY KEY, digest TEXT NOT NULL, received INTEGER NOT NULL, body TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS quotes (id TEXT PRIMARY KEY, digest TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS trials (
            decision_id TEXT PRIMARY KEY, mint TEXT NOT NULL, action_ns INTEGER NOT NULL,
            model_sha256 TEXT NOT NULL, feature_sha256 TEXT NOT NULL, features TEXT NOT NULL,
            state TEXT NOT NULL, due INTEGER, deadline INTEGER, entry_ns INTEGER, entry_quote TEXT,
            qty REAL, exit_quote TEXT, resolved_ns INTEGER, net_usd REAL);
          CREATE INDEX IF NOT EXISTS probe_release ON trials(resolved_ns) WHERE due IS NOT NULL;
          CREATE INDEX IF NOT EXISTS trials_window ON trials (state,mint,due,deadline);
        """)
        with self.db:
            self.db.execute("INSERT INTO metadata VALUES ('scheme',?),('state','connected')", (root,))

    def close(self):
        self.db.close()

    def status(self):
        return {r[0]:r[1] for r in self.db.execute('SELECT state, COUNT(*) FROM trials GROUP BY state')}

    def coverage(self):
        """Accounting for WAIT events actually received; never a claim about missing feed data."""
        counts = self.status()
        seen = sum(counts.values())
        rejected = sum(counts.get(k, 0) for k in REJECTED)
        return dict(observed_wait=seen, rejected=rejected, admitted=seen-rejected,
                    priced=counts.get('priced', 0), by_state=counts)

    def push(self, msg, receive_ns=None):
        """receive_ns enforces same-clock real-time freshness in CLI; None is only for deterministic tests."""
        require(isinstance(msg, dict), 'input must be a versioned event object')
        kind, eid, when = (msg.get(k) for k in ('kind', 'id', 'mono_ns'))
        require(msg.get('schema') == SCHEMA and msg.get('clock_id') == self.clock_id and word(eid)
                and positive_int(when) and when < 2**63-60*NS and kind in ('decision','quote','gap_start','gap_end','watermark'),
                'invalid event or wrong clock domain')
        event = digest(msg)
        ingested = when if receive_ns is None else receive_ns
        require(positive_int(ingested) and ingested < 2**63-60*NS, 'invalid ingress clock')
        with self.db:
            # First write takes the lock, so concurrent duplicate insertions cannot race validation.
            cursor = self.db.execute('INSERT OR IGNORE INTO events VALUES (?,?,?,?)', (eid,event,ingested,encoded(msg)))
            if not cursor.rowcount:
                require(self.db.execute('SELECT digest FROM events WHERE id=?',(eid,)).fetchone()[0] == event,
                        'repeated event ID with changed body')
                return False
            if receive_ns is not None:
                require(positive_int(receive_ns) and 0 <= receive_ns-when <= 2*NS,
                        'stale/non-prospective event or source uses a different monotonic clock')
            last = self.db.execute("SELECT v FROM metadata WHERE k='last_ns'").fetchone()
            require(last is None or when > int(last[0]), 'same-clock input must be strictly increasing')
            last_ingested = self.db.execute("SELECT v FROM metadata WHERE k='last_ingested'").fetchone()
            require(last_ingested is None or ingested > int(last_ingested[0]), 'sidecar ingress clock regressed')
            self.db.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)",
                                [('last_ns', str(when)),('last_ingested', str(ingested))])
            when = ingested  # no fill before the sidecar itself sees the normalized event
            # The timestamp of gap discovery needn't be its start. Refuse instead of maturing crossed windows.
            if kind == 'gap_start':
                require(self._connected(), 'unpaired gap_start')
                self.db.execute("UPDATE metadata SET v='gap' WHERE k='state'")
                self.db.execute("""UPDATE trials SET state=CASE state WHEN 'pending' THEN 'gap_before_entry'
                                ELSE 'gap_after_entry' END,resolved_ns=? WHERE state IN ('pending','open')""", (when,))
                return True
            if kind == 'gap_end':
                require(not self._connected(), 'gap_end without gap_start')
                self.db.execute("UPDATE metadata SET v='connected' WHERE k='state'")
                return True
            require(self._connected() or kind in ('decision','watermark'), 'quote during known gap')
            self.db.execute("""UPDATE trials SET state=CASE state WHEN 'pending' THEN 'entry_unfilled'
                            ELSE 'exit_unpriced' END,resolved_ns=? WHERE state IN ('pending','open') AND deadline<?""",
                            (when,when))
            if kind == 'decision':
                self._decision(eid, when, msg)
            elif kind == 'quote':
                self._quote(when, msg)
        return True

    def _connected(self):
        return self.db.execute("SELECT v FROM metadata WHERE k='state'").fetchone()[0] == 'connected'

    def _decision(self, eid, when, msg):
        mint, model, feature, xs = (msg.get(k) for k in ('mint', 'model_sha256', 'feature_sha256','features'))
        require(msg.get('action') == 'WAIT' and word(mint) and sha(model) and sha(feature)
                and isinstance(xs,list) and 0 < len(xs) <= 1024 and all(finite(x) for x in xs),
                'expected decision-time feature snapshot from an explicit prospective WAIT')
        veto = msg.get('admission_veto')
        require(veto in (None, 'gap_at_decision', 'late_at_ingress'), 'invalid prospective veto')
        observed = msg.get('decision_observed_ns', when)
        require(positive_int(observed) and observed <= when, 'invalid WAIT observation clock')
        # A previous probe must have released the slot *by this decision*, not just by dequeue.
        # Only admitted trials have a due timestamp. A later exit must not grant an earlier WAIT.
        limit = POLICY['max_pending']
        occupied = self.db.execute("""SELECT COUNT(*) FROM (SELECT 1 FROM trials WHERE due IS NOT NULL
                AND (resolved_ns IS NULL OR resolved_ns>?) LIMIT ?)""", (observed,limit)).fetchone()[0]
        state = (veto or ('gap_at_decision' if not self._connected() else
                          'capacity_blocked' if occupied >= limit else 'pending'))
        due = when+POLICY['entry_delay_ns'] if state == 'pending' else None
        deadline = due+POLICY['entry_window_ns'] if due is not None else None
        self.db.execute("""INSERT INTO trials (decision_id,mint,action_ns,model_sha256,feature_sha256,features,
                        state,due,deadline,resolved_ns) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                        (eid,mint,when,model,feature,encoded(xs),state,due,deadline,when if state!='pending' else None))

    def _quote(self, when, msg):
        mint, qid, proof = (msg.get(k) for k in ('mint','quote_identity_sha256','proof_sha256'))
        x, y, rx, proof_ready = (msg.get(k) for k in ('reserve_sol','reserve_token','quote_received_ns','proof_ready_ns'))
        require(msg.get('venue') == 'pump_curve' and msg.get('asset') == 'SOL' and word(mint)
                and sha(qid) and sha(proof) and finite(x) and finite(y) and 0 < x <= 1e18 and 0 < y <= 1e18
                and positive_int(rx) and positive_int(proof_ready) and rx <= proof_ready <= when,
                'unsupported or unproven normalized quote')
        quote_value = digest([mint,x,y])
        is_new = self.db.execute('INSERT OR IGNORE INTO quotes VALUES (?,?)', (qid,quote_value)).rowcount
        if not is_new:
            require(self.db.execute('SELECT digest FROM quotes WHERE id=?',(qid,)).fetchone()[0] == quote_value,
                    'repeated quote ID with changed reserves or mint')
            return
        if when-rx > POLICY['quote_max_age_ns']:
            return
        active = self.db.execute("""SELECT decision_id,state,qty FROM trials WHERE state IN ('pending','open')
                                 AND mint=? AND due<=? AND deadline>=?""", (mint,rx,when)).fetchall()
        for d in active:
            if d['state'] == 'pending':
                due = when+POLICY['hold_ns']+POLICY['exit_delay_ns']
                deadline = due+POLICY['exit_window_ns']
                self.db.execute("""UPDATE trials SET state='open',due=?,deadline=?,entry_ns=?,entry_quote=?,qty=?
                                WHERE decision_id=?""", (due,deadline,when,qid,purchase(POLICY,x,y),d['decision_id']))
            else:
                net = proceeds(POLICY,d['qty'],x,y)-POLICY['size_usd']
                self.db.execute("""UPDATE trials SET state='priced',exit_quote=?,resolved_ns=?,net_usd=?
                                WHERE decision_id=?""", (qid,when,net,d['decision_id']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--clock-id', required=True)
    args = parser.parse_args()
    store = None
    try:
        require(args.db.suffix == '.sqlite', 'use a dedicated research .sqlite file')
        store = Shadow(args.db,args.clock_id)
        while line := sys.stdin.buffer.readline(256*1024+1):
            received = time.monotonic_ns()
            require(len(line) <= 256*1024 and line.endswith(b'\n'), 'truncated or oversized event')
            store.push(strict_json(line),received)
    except (OSError,ValueError,sqlite3.Error,OverflowError) as e:
        print('blocked: '+str(e),file=sys.stderr)
        return 2
    finally:
        if store is not None:
            print(encoded({'schema': SCHEMA,'trials':store.status(),'coverage':store.coverage(),'source': 'trusted prospective adapter required'}))
            store.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
