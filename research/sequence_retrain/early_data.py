"""Optional predeclared July 9–10 V1 training augmentation (archive proxy only)."""
import argparse
import csv
from collections import Counter
import gzip
import io
from itertools import groupby
import json
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZipFile

from .data import COHORTS, EXEC, LOOKBACK, PIN, first_signal, outcome, sha, utc

PIN_V1_14 = "7e177f81732948ff8adcf07c6c762710fb39c154644f18834ec52ec925b51dd9"
V1_PARTITION = "Slinky21/Pumpfun_Memecoin_Corpus:13bec2bf3089d56d50c35e602616d1b993bb37f5:trades-00014.parquet"
PLACEHOLDER_ACTOR = "BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s"


def all_core_mints(archive):
    if sha(archive) != PIN:
        raise ValueError("core ZIP digest mismatch")
    mints = set()
    with ZipFile(archive) as z:
        for name in COHORTS.values():
            paths = [k for k in z.namelist() if k.endswith("/data/" + name + ".csv.gz")]
            if len(paths) != 1:
                raise ValueError("core ZIP member mismatch")
            with z.open(paths[0]) as blob, gzip.GzipFile(fileobj=blob) as raw:
                for r in csv.DictReader(io.TextIOWrapper(raw,encoding="utf-8")):
                    if r["mint"]:
                        mints.add(r["mint"])
    return mints


def run(parquet, archive, core, old_manifest, out, manifest):
    import duckdb
    if sha(parquet) != PIN_V1_14:
        raise ValueError("public V1 training shard digest mismatch")
    metadata = json.loads(old_manifest.read_text())
    if (metadata.get("corpus_sha256") != sha(core) or metadata.get("source_sha256") != PIN
        or metadata.get("tier") != "archive_proxy" or metadata.get("fresh_holdout") is not False):
        raise ValueError("core corpus or manifest mismatch")
    if out.exists() or manifest.exists() or out.resolve() == manifest.resolve():
        raise ValueError("cannot overwrite output")
    reserved_mints = all_core_mints(archive)  # includes inactive mints; never examine their outcomes
    db = duckdb.connect(config={"threads":2,"memory_limit":"960MB","temp_directory":""})
    db.read_parquet(str(parquet)).create_view("raw_ticks")
    raw_count, ta, tb = db.sql("""select count(*), floor(min(epoch(event_time)))::bigint,
        floor(max(epoch(event_time)))::bigint+1 from raw_ticks""").fetchall()[0]
    if not (1783555200 <= ta < tb <= 1783728000 and tb <= metadata["split_meta"]["train"]["from_s"]):
        raise ValueError("unexpected data outside predeclared 9–10 July UTC")
    db.sql("""create view eligible as select mint,floor(epoch(event_time))::bigint as sec,
        event_time,id,tx_signature,user_wallet,is_buy,sol_amount,v_sol_bonding_curve/1e9 as reserve,
        price_sol from raw_ticks where source='pumpdev' and mint is not null and length(mint)>0
        and tx_signature is not null and length(tx_signature)>0 and id is not null
        and event_time is not null and is_buy is not null and seconds_since_launch between 0 and 80
        and isfinite(sol_amount) and sol_amount>0 and isfinite(token_amount) and token_amount>0
        and isfinite(price_sol) and price_sol>0 and isfinite(v_sol_bonding_curve) and v_sol_bonding_curve>0
        and isfinite(v_tokens_bonding_curve) and v_tokens_bonding_curve>0
        and sol_amount/(token_amount*price_sol) between 0.01 and 100
        and price_sol/(v_sol_bonding_curve/v_tokens_bonding_curve/1000) between .999999 and 1.000001""")
    eligible = db.sql("select count(*) from eligible").fetchall()[0][0]
    db.sql("""create view single_sig as select * from eligible qualify count(*) over
        (partition by mint,tx_signature)=1""")
    total = db.sql("select count(*) from single_sig").fetchall()[0][0]
    cur = db.execute("""select mint,sec,user_wallet,is_buy,sol_amount,reserve,price_sol
        from single_sig order by mint,sec,event_time,id,tx_signature""")
    def stream():
        while chunk := cur.fetchmany(8192):
            yield from chunk
    rows, counts = [], Counter()
    overlapping, overlap_rows, usable_rows, unique_mints = 0,0,0,0
    for mint, group in groupby(stream(),key=lambda r:r[0]):
        tape = [(sec,"" if actor is None or actor == PLACEHOLDER_ACTOR else actor,side,vol,x,p)
                for _,sec,actor,side,vol,x,p in group]
        if mint in reserved_mints:
            overlapping += 1
            overlap_rows += len(tape)
            continue
        usable_rows += len(tape)
        unique_mints += 1
        signal = first_signal(tape,ta,tb)
        if signal is None:
            continue
        t,steps,depth = signal
        label = outcome(tape,t)
        counts[label["status"]] += 1
        rows.append(dict(id=f"{mint}:{t}",mint=mint,decision_time=t,
            step_times=list(range(t-LOOKBACK+1,t+1)),steps=steps,split="train",tier="archive_proxy",
            source="v1_july9_10_training_only",source_clock="archive_event_s",
            execution_scenario="base_proxy_2s",venue="pumpfun_sol_archive_tag",
            quote_provenance="archive_tag_unverified",
            blockers=["no_receipt_or_proof_clock","no_quote_mint_proof",
                      "virtual_reserves_and_scenario_fees_only"],
            depth_sol=depth,**EXEC,**label))
    if not rows:
        raise ValueError("no non-overlapping early-July training sequences")
    rows.sort(key=lambda r:(r["decision_time"],r["mint"]))
    with out.open("xb") as file, core.open("rb") as baseline:
        for row in rows:
            file.write((json.dumps(row,separators=(",",":"),allow_nan=False)+"\n").encode())
        copyfileobj(baseline,file)  # preserve every frozen core row byte-for-byte
    train = metadata["split_meta"]["train"]
    train["status_counts"] = dict(Counter(train["status_counts"]) + counts)
    train["decisions"] += len(rows)
    train["from_s"],train["from_utc"] = ta,utc(ta)
    metadata.update(core_corpus_sha256=metadata["corpus_sha256"],corpus_sha256=sha(out),
        supplemental_training=dict(source=V1_PARTITION,sha256=PIN_V1_14,from_utc=utc(ta),
            through_exclusive_utc=utc(tb),raw_rows=raw_count,filtered_rows=eligible,
            ambiguous_repeated_signature_rows_excluded=eligible-total,
            overlapping_core_mints_excluded=overlapping,overlapping_rows_excluded=overlap_rows,
            usable_rows=usable_rows,usable_mints=unique_mints,decisions=len(rows),
            status_counts=dict(counts),economic_holdout=False))
    with manifest.open("x",encoding="utf-8") as file:
        json.dump(metadata,file,indent=2,allow_nan=False)
        file.write("\n")
    return metadata["supplemental_training"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("parquet","archive","core","core-manifest","out","manifest"):
        p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.parquet,a.archive,a.core,a.core_manifest,a.out,a.manifest),indent=2))


if __name__=="__main__":
    main()
