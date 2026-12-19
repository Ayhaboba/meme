from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile


STATUSES = ("planned", "fit", "scored", "error")
KINDS = ("hypothesis", "parameter_variant", "model", "validation")
DIGESTS = ("prediction_sha", "score_sha", "outcome_sha")
HEX = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
SAFE_TEXT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}")


def parse(obj):
    if not isinstance(obj, dict):
        raise ValueError("event must be a JSON object")
    rec = {}
    for key in ("author", "experiment_id", "mechanism_id", "family"):
        value = obj.get(key)
        valid = isinstance(value, str) and value == value.strip()
        if valid and key == "family":
            valid = 0 < len(value) <= 160 and value.isprintable()
        elif valid:
            valid = bool(SAFE_TEXT.fullmatch(value))
        if not valid:
            raise ValueError(f"{key} must be a stable short identifier")
        rec[key] = value
    for key, allowed in (("status", STATUSES), ("kind", KINDS)):
        value = obj.get(key)
        if value not in allowed:
            raise ValueError(f"{key} not recognized")
        rec[key] = value

    raw_ts = obj.get("timestamp")
    if not isinstance(raw_ts, str):
        raise ValueError("timestamp must be ISO8601 with timezone")
    ts = datetime.fromisoformat(raw_ts)
    if ts.tzinfo is None or ts.utcoffset() is None:
        raise ValueError("timestamp timezone required")
    rec["timestamp"] = ts.astimezone(timezone.utc).isoformat()
    for key in ("source_sha", "cohort_sha", *DIGESTS):
        value = obj.get(key)
        if key != "source_sha" and value is None:
            continue
        if not isinstance(value, str) or not HEX.fullmatch(value):
            raise ValueError(f"invalid {key}")
        rec[key] = value

    n = obj.get("priced_n")
    matched = obj.get("matched_strict")
    if type(n) is not int or n < 0 or type(matched) is not bool:
        raise ValueError("priced_n requires nonnegative integer; matched_strict requires boolean")
    if rec["status"] != "scored" and (n or matched or any(k in rec for k in DIGESTS)):
        raise ValueError("only a scored event may claim evidence")
    rec["priced_n"] = n
    rec["matched_strict"] = matched
    reason = obj.get("reason")
    # Only permit a short stable code, not producer exception text or secrets.
    if rec["status"] == "error" and isinstance(reason, str) and SAFE_TEXT.fullmatch(reason):
        rec["reason"] = reason
    return ts.astimezone(timezone.utc), rec


def strict_object(items):
    result = {}
    for k, v in items:
        if k in result:
            raise ValueError(f"duplicate JSON key {k}")
        result[k] = v
    return result


def ingest(paths):
    latest = {}
    seen_versions = {}
    torn = []
    for path in sorted({Path(p).resolve() for p in paths}):
        with path.open("rb") as fp:
            # Snapshot length: do not follow a producer actively appending.
            size_left = os.fstat(fp.fileno()).st_size
            line_no = 0
            while size_left:
                raw = fp.readline(min(size_left, 1_000_001))
                if not raw:
                    raise ValueError(f"{path.name}: ledger truncated during read")
                line_no += 1
                size_left -= len(raw)
                if len(raw) > 1_000_000:
                    raise ValueError(f"{path.name}:{line_no}: event too large")
                if not raw.strip():
                    continue
                try:
                    obj = json.loads(raw, object_pairs_hook=strict_object)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if size_left == 0 and not raw.endswith(b"\n"):
                        torn.append(path.name)
                        break
                    raise ValueError(f"{path.name}:{line_no}: malformed JSON") from exc
                try:
                    ts, rec = parse(obj)
                except ValueError as exc:
                    raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
                key = (rec["author"], rec["experiment_id"])
                version = (*key, ts)
                if version in seen_versions and seen_versions[version] != rec:
                    raise ValueError(f"conflicting revisions for {key} at {rec['timestamp']}")
                seen_versions[version] = rec
                if key in latest:
                    before, prev = latest[key]
                    if any(rec[k] != prev[k] for k in ("kind", "mechanism_id", "family")):
                        raise ValueError(f"experiment identity changed for {key}")
                    if before >= ts:
                        continue
                latest[key] = (ts, rec)
    return [rec for _, rec in sorted(latest.values(), key=lambda row: (row[0], row[1]["author"], row[1]["experiment_id"]))], sorted(torn)


def summarize(records, torn_paths=()):
    scored = [r for r in records if r["status"] == "scored"]
    hypothesis = [r for r in scored if r["kind"] in {"hypothesis", "parameter_variant"}]
    models = [r for r in scored if r["kind"] == "model"]

    def profile(rows):
        return {
            "scored_runs": len(rows),
            "priced_runs": sum(r["priced_n"] > 0 for r in rows),
            "strict_matched_runs": sum(r["matched_strict"] for r in rows),
            "strict_matched_with_priced_evidence_runs": sum(r["matched_strict"] and r["priced_n"] > 0 for r in rows),
            "scored_mechanisms": sorted({r["mechanism_id"] for r in rows}),
        }

    def groups(key):
        hashes = defaultdict(list)
        for rec in scored:
            if key in rec:
                # A cohort hash makes identical predictions on disjoint test folds distinguishable.
                cohort = rec.get("cohort_sha", rec["source_sha"])
                hashes[(cohort, rec[key])].append(f"{rec['author']}/{rec['experiment_id']}")
        return [{"cohort_sha": cohort, "digest": h, "runs": sorted(ids)}
                for (cohort, h), ids in sorted(hashes.items()) if len(ids) > 1]

    by_author = sorted({r["author"] for r in records})
    return {
        "schema": "meme.marathon.registry.v1",
        "event_count_latest": len(records),
        "insufficient_support_latest": sum(
            r["status"] == "error" and r.get("reason") == "too_few_train_eligible_scores" for r in records
        ),
        "status_counts": {k: sum(r["status"] == k for r in records) for k in STATUSES},
        "fit_or_scored_models_latest": sum(r["kind"] == "model" and r["status"] in {"fit", "scored"} for r in records),
        "latest_timestamp": max((r["timestamp"] for r in records), default=None),
        "source_shas": sorted({r["source_sha"] for r in records}),
        "hypotheses": {**profile(hypothesis), "scored_parameter_variants": sum(r["kind"] == "parameter_variant" for r in hypothesis)},
        "models": profile(models),
        "validation": profile([r for r in scored if r["kind"] == "validation"]),
        "author_status_counts": {a: dict(Counter(r["status"] for r in records if r["author"] == a)) for a in by_author},
        "family_scored_counts": dict(sorted(Counter(r["family"] for r in scored).items())),
        "duplicate_groups": {key: groups(key) for key in DIGESTS},
        "scored_without_fingerprint": sum(not any(k in r for k in DIGESTS) for r in scored),
        "ignored_partial_trailing_paths": list(torn_paths),
    }


def atomic_json(path, result):
    path = Path(path)
    name = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as fp:
            name = fp.name
            json.dump(result, fp, indent=2, ensure_ascii=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)
