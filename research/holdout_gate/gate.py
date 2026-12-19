"""Offline preregistration and *pre-outcome* gate. Never opens a data archive."""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath

BASE = "dbaee20eb3a6a8ecdfd956b2e1161646d4eb5182"
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
# Only previously published Markdown is used to substantiate the real verdict.
AUDITS = {
    "reports/research/aug17-economic-gate.md": "dba14d85ec721a2542651f4e99001219023a7b33df37aca5d9bba47a5a46112f",
    "reports/research/dataset-preflight.md": "60b6c7699745c786485fa81037d91f8384acda5b8d921726fe1a088bc5fed50e",
    "EXECUTION_SPEC.md": "2baae460a251dd63a10dad8eade7f0e96c8a140f91ac498bf4a0c9ee700eb730",
}
ROLES = ("candidate", "rules", "control", "execution", "development_report", "weights")
EVIDENCE = (
    "complete_independent_inventory_and_denominator",
    "receipt_decoder_proof_and_consumer_clocks_for_admitted_revisions",
    "independent_exact_sol_asset_known_before_cutoff",
    "ordered_actual_size_reserves_and_two_sided_costs_or_bounds",
)
def sha(b):
    return hashlib.sha256(b).hexdigest()

def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

def pairs(rows):
    result = {}
    for k, v in rows:
        if k in result:
            raise ValueError(f"duplicate JSON key {k}")
        result[k] = v
    return result

def readjson(raw):
    def invalid(x):
        raise ValueError(f"invalid JSON number {x}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)

def git(*args):
    p = subprocess.run(["git", "--no-replace-objects", "-C", str(REPO), *args],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if p.returncode:
        raise ValueError("pinned Git object unavailable; use a checkout with the named commit")
    return p.stdout

def revision(oid):
    if not isinstance(oid, str) or not re.fullmatch(r"[a-f0-9]{40}", oid):
        raise ValueError("require the full immutable Git commit, not a branch or tag")
    if git("cat-file", "-t", oid).strip() != b"commit":
        raise ValueError("object is not a commit")
    return oid

def blob_oid(oid, name):
    """Only inspect git tree entries for user-selected strategy files, not their contents."""
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.\-/]+", name)
            or name.startswith("/") or str(PurePosixPath(name)) != name
            or any(p in (".", "..", ".git") for p in name.split("/"))):
        raise ValueError("expected a safe relative tracked file path")
    data = git("ls-tree", "-z", oid, "--", name)
    if not data:
        raise ValueError(f"untracked at frozen commit: {name}")
    meta, sep, path = data.rstrip(b"\0").partition(b"\t")
    mode, kind, object_id = meta.split()
    if not sep or path.decode() != name or mode not in (b"100644", b"100755") or kind != b"blob":
        raise ValueError("only a regular tracked blob may be registered")
    return object_id.decode()

def bounded_blob(oid, limit):
    if int(git("cat-file", "-s", oid)) > limit:
        raise ValueError("metadata file too large")
    return git("cat-file", "blob", oid)

def design_hash():
    # Version-lock the preregistered limits AND the release implementation.
    return sha(canonical({n: sha((HERE / n).read_bytes())
                          for n in ("protocol.json", "gate.py", "checks.py", "quality.py")}))

def draft(source, files):
    revision(source)
    if set(files) != set(ROLES) or any(not isinstance(files[k],str) for k in ROLES):
        raise ValueError("missing or non-string preregistration artifact")
    if not files["candidate"].endswith((".py", ".json", ".npz")):
        raise ValueError("candidate must reference code/config/weights")
    if not files["development_report"].endswith(".md"):
        raise ValueError("development_report must reference a tracked report")
    # RULE_ONLY is a mandatory explicit declaration, not a default when a weight file is missing.
    entries = {k: ({"path": v, "kind": "rule_without_fitted_weights"}
                   if k == "weights" and v == "RULE_ONLY" else
                   {"path": v, "blob": blob_oid(source, v)}) for k, v in files.items()}
    plan = {"protocol": "H17-sealed-v1", "source_commit": source,
            "design_sha256": design_hash(), "artifacts": entries}
    return {**plan, "registration_sha256": sha(canonical(plan))}

def verified_registration(ref, name):
    revision(ref)
    if not re.fullmatch(r"research/holdout_gate/registrations/[A-Za-z0-9_-]+\.json",name):
        raise ValueError("use a committed registration JSON under research/holdout_gate/registrations")
    original = readjson(bounded_blob(blob_oid(ref, name), 100_000))
    files = {r: original["artifacts"][r]["path"] for r in ROLES}
    fresh = draft(original["source_commit"], files)
    if original != fresh:
        raise ValueError("registration differs from pinned files, design or checksum")
    git("merge-base", "--is-ancestor", original["source_commit"], ref)
    return fresh["registration_sha256"]

def gate(registration, evidence):
    """Conservative tri-state: missing/unverified claims never become a permission."""
    if set(evidence) != set(EVIDENCE):
        raise ValueError("wrong coverage/causality evidence schema")
    failures = [k for k in EVIDENCE if evidence[k] is not True]
    preflight = ([] if registration else ["no_committed_candidate_and_rules"]) + failures
    return {"preflight": "BLOCKED_BEFORE_OUTCOMES" if preflight else "METADATA_CHECKS_SATISFIED",
            "blockers": preflight, "economic_verdict": "NOT_EVALUATED",
            "open_outcomes": False, "promote": False}

def reserved(ref=None, name=None):
    if bool(ref) != bool(name):
        raise ValueError("registration commit and path required together")
    revision(BASE)
    for path, digest in AUDITS.items():
        if sha(bounded_blob(blob_oid(BASE, path), 200_000)) != digest:
            raise ValueError("prior audit digest mismatch")
    registration = verified_registration(ref, name) if ref else None
    # Evidence from the allowlisted audit only. Never infer a full day from 1,440 occupied
    # minutes, or price-proof arrival from block_time/trade ingest or a later RPC result.
    from research.holdout_gate.quality import evidence as review, AUG17_PRIOR
    evidence = review(AUG17_PRIOR)
    return {**gate(registration, evidence), "dataset": "Slinky21 V2 / Aug17 UTC",
            "input": "pinned published audit notes only", "audit_base": BASE,
            "audits": AUDITS, "registration_sha256": registration,
            "provenance": "Half-hour QA only; txmeta lacks receipt time, trade/create lack unambiguous contemporaneous quote mint.",
            "time_support": {"distinct_reserved_dates": 1, "fresh_dates_needed_for_confirmation": 5},
            "closed_archive_read": False, "orders": False}

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    cmds=ap.add_subparsers(dest="action")
    c=cmds.add_parser("check",help="verify the pinned metadata only; sealed result exits 2")
    c.add_argument("--registration-commit"); c.add_argument("--registration-path")
    f=cmds.add_parser("draft",help="print a draft for separate immutable publication before unsealing")
    f.add_argument("--source", required=True)
    for role in ROLES:
        f.add_argument("--"+role.replace("_","-"), required=True)
    cmds.add_parser("demo",help="exercise the economic rules only on built-in invented accounts")
    args=ap.parse_args(argv)
    try:
        if args.action=="draft":
            x=draft(args.source,{k:getattr(args,k) for k in ROLES}); code=0
        elif args.action=="demo":
            from research.holdout_gate.checks import demo
            x=demo(); code=0
        else:
            x=reserved(getattr(args,"registration_commit",None),getattr(args,"registration_path",None)); code=2
    except (ValueError, KeyError, TypeError, OSError, UnicodeError) as e:
        x={"preflight":"INVALID_METADATA","error":str(e),"open_outcomes":False,
           "economic_verdict":"NOT_EVALUATED","promote":False}; code=2
    print(json.dumps(x,ensure_ascii=False,indent=2,sort_keys=True)); return code

if __name__=="__main__":
    raise SystemExit(main())
