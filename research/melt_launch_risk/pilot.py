"""Fit a causal-prefix (event-time proxy) MELT launch-risk research classifier."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import math

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).parent
PLAN = json.loads((HERE / 'protocol.json').read_text())
META_SHA = {
    'labels.parquet': '9fcf8aff60d2102b70a612521303a16a54e9a017ab57d2ce9134ea0ee704d13f',
    'memecoin.parquet': '7558a0a716d4ad1a7c4fb079ab8efae6ef7cc06580fabadc8dbbc206ef48bdd8',
}
AGE = PLAN['age_s']
VALID_TYPES = {'mint&swap', 'swap'}
COLS = ['mint', 'timestamp', 'type', 'signature', 'sol_amount', 'token_amount',
        'price', 'block_slot', 'block_index']


def sha256(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def epoch(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def date(ts):
    return datetime.fromtimestamp(ts, timezone.utc).date().isoformat()


def input_files(folder):
    paths = {}
    for name, expect in {**META_SHA, **PLAN['shards']}.items():
        p = folder / name
        if not p.is_file() or sha256(p) != expect:
            raise ValueError(f'missing input or SHA256 mismatch: {p}')
        paths[name] = p
    return paths


def load_maps(paths):
    meta = {}
    for r in pq.read_table(paths['memecoin.parquet'],
                           columns=['mint_addr', 'creation_time', 'migrate_time', 'creator']).to_pylist():
        mint = r['mint_addr']
        if mint in meta:
            raise ValueError('duplicate metadata mint')
        meta[mint] = (r['creation_time'], r['migrate_time'], r['creator'])
    labels = {}
    for r in pq.read_table(paths['labels.parquet'], columns=['mint_address', 'label']).to_pylist():
        m = r['mint_address']
        if m in labels or r['label'] not in {'high', 'medium', 'low'}:
            raise ValueError('duplicate label or unknown label name')
        labels[m] = r['label']
    if set(meta) != set(labels):
        raise ValueError('label / metadata mint sets differ')
    return meta, labels


def read_prefixes(paths, meta):
    grouped, audit = defaultdict(list), Counter()
    asset_sets = []
    for shard in PLAN['shards']:
        pf = pq.ParquetFile(paths[shard])
        audit['raw_transactions'] += pf.metadata.num_rows
        shard_mints = set()
        for b in pf.iter_batches(batch_size=32768, columns=COLS):
            c = b.to_pydict()
            shard_mints.update(c['mint'])
            for row in zip(*(c[k] for k in COLS)):
                mint, t, kind, _, v, tok, pr, slot, ix = row
                if mint not in meta:
                    audit['transaction_missing_metadata'] += 1
                    continue
                birth, migration, _ = meta[mint]
                if not (isinstance(birth,int) and isinstance(migration,int) and isinstance(t,int)
                        and birth <= t < birth + AGE and t < migration and kind in VALID_TYPES):
                    continue
                if (not all(x is not None and math.isfinite(x) and x != 0 for x in (v,tok,pr))
                        or v * tok >= 0 or not isinstance(slot,int) or not isinstance(ix,int)):
                    audit['invalid_prefix_trade'] += 1
                    continue
                grouped[mint].append(row)
        asset_sets.append(shard_mints)
    audit['seen_mints'] = len(set.union(*asset_sets))
    audit['overlap_mints_across_shards'] = len(set.intersection(*asset_sets))
    return grouped, audit


def make_features(rows, birth, audit):
    """Call only for the fixed 60s prefix; require observed creation transaction."""
    seen, order, good = set(), set(), []
    for r in rows:
        _, t, kind, sig, v, tok, pr, slot, ix = r
        if not (birth <= t < birth+AGE and kind in VALID_TYPES):
            continue  # explicit at function boundary too
        if r in seen:
            audit['exact_duplicate_prefix_trade'] += 1
            continue
        seen.add(r)
        if (slot, ix) in order:
            audit['ambiguous_order_mints'] += 1
            return
        order.add((slot, ix))
        good.append(r)
    good.sort(key=lambda r: (r[7], r[8]))
    if not good or not (good[0][1] == birth and good[0][2] == 'mint&swap'):
        audit['no_observed_creation_mints'] += 1
        return
    if any(n[1] < p[1] for p, n in zip(good, good[1:])):
        audit['timestamp_order_conflict_mints'] += 1
        return
    t = np.asarray([r[1]-birth for r in good])
    v = np.asarray([r[4] for r in good])
    pr = np.abs(np.asarray([r[6] for r in good]))
    logpr = np.log(pr) - math.log(pr[0])
    sol_volume = float(np.abs(v).sum())
    resume = np.diff(t)
    return np.asarray((
        math.log1p(sol_volume), math.log1p(len(good)), len(set(t))/AGE,
        np.mean(v < 0), -v.sum()/sol_volume, abs(v[0])/sol_volume,
        np.abs(v[t<15]).sum()/sol_volume, np.abs(v[t>=45]).sum()/sol_volume,
        logpr[-1], logpr.max()-logpr.min(),
        np.linalg.norm(np.diff(logpr)), np.max(np.r_[resume, AGE-t[-1]])/AGE,
    ), dtype=np.float64)


def select(grouped, meta, labels, audit):
    train_until = epoch(PLAN['split']['train_before_utc'])
    val_until = epoch(PLAN['split']['validation_before_utc'])
    out = defaultdict(list)
    for mint, rows in grouped.items():
        birth, migration, creator = meta[mint]
        if migration <= birth + AGE:
            audit['already_migrated_mints'] += 1
            continue
        feat = make_features(rows, birth, audit)
        if feat is None:
            continue
        maturity = migration + PLAN['post_migration_label_window_s']
        window_end = birth + AGE
        if window_end < train_until:
            if maturity >= train_until:
                audit['purged_immature_train'] += 1
                continue
            split = 'train'
        elif window_end < val_until:
            if maturity >= val_until:
                audit['purged_immature_validation'] += 1
                continue
            split = 'validation'
        else:
            split = 'test'
        out[split].append((birth, mint, creator, feat, int(labels[mint]=='high')))
    for records in out.values():
        records.sort(key=lambda r: (r[0],r[1]))
    return out


def evaluate(rows, bootstrap=300):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def matrices(records):
        return np.stack([r[3] for r in records]), np.array([r[4] for r in records])

    x, y = matrices(rows['train'])
    one = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    linear = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    hist = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=15, min_samples_leaf=30,
                                          l2_regularization=1, learning_rate=.05, random_state=42,
                                          early_stopping=False)
    one.fit(x[:,:1], y)
    linear.fit(x, y)
    hist.fit(x, y)
    prevalence = float(y.mean())
    previous_creators = {r[2] for key in ('train','validation') for r in rows[key] if r[2]}
    score = {}
    for key in ('validation','test','unseen_creator_test'):
        rec = rows['test'] if key.endswith('test') else rows[key]
        if key == 'unseen_creator_test':
            rec = [r for r in rec if r[2] and r[2] not in previous_creators]
        if not rec:
            score[key] = {'n':0}
            continue
        xx, yy = matrices(rec)
        preds = {
            'training_prior': np.full(len(yy), prevalence),
            'volume_logit': one.predict_proba(xx[:,:1])[:,1],
            'prefix_logit': linear.predict_proba(xx)[:,1],
            'prefix_hgb': hist.predict_proba(xx)[:,1],
        }
        m = {}
        for tag, p in preds.items():
            m[tag] = dict(AP=float(average_precision_score(yy,p)), Brier=float(brier_score_loss(yy,p)),
                          LogLoss=float(log_loss(yy,p,labels=[0,1])),
                          AUROC=float(roc_auc_score(yy,p)) if len(set(yy))==2 else None)
        days = defaultdict(list)
        for i,r in enumerate(rec):
            days[r[0]//86400].append(i)
        score[key] = dict(n=len(yy), high=int(sum(yy)), n_days=len(days),
                          date_min=date(rec[0][0]),date_max=date(rec[-1][0]),metrics=m)
        if key == 'test' and len(days)>=10:
            block = list(days.values())
            rng = np.random.default_rng(42)
            deltas = []
            for ids in rng.integers(len(block),size=(bootstrap,len(block))):
                idx = np.array([i for k in ids for i in block[k]])
                deltas.append(average_precision_score(yy[idx],preds['prefix_hgb'][idx])
                              -average_precision_score(yy[idx],preds['volume_logit'][idx]))
            score[key]['HGB_minus_volume_AP_day_bootstrap95'] = np.quantile(deltas,[.025,.975]).tolist()
    score['train'] = dict(n=len(y),high=int(sum(y)),date_min=date(rows['train'][0][0]),
                          date_max=date(rows['train'][-1][0]))
    return score


def run(folder):
    paths = input_files(folder)
    meta, labels = load_maps(paths)
    groups, audit = read_prefixes(paths, meta)
    out = select(groups, meta, labels, audit)
    return dict(revision=PLAN['revision'], protocol_sha256=sha256(HERE/'protocol.json'),
                source_cohort=dict(n=len(meta), labels=dict(Counter(labels.values()))),
                audit=dict(audit, with_any_prefix_trade=len(groups),
                           used_mints=sum(map(len,out.values()))),
                model_evaluation=evaluate(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    res = json.dumps(run(args.data), indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(res+'\n')
    print(res)


if __name__ == '__main__':
    main()
