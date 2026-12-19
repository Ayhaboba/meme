"""Reproducible, time-disjoint one-hour samples from the independent October tape."""
from pathlib import Path
import sys,json,hashlib
from sources import download
from oracle import ROOT,build
WINDOWS=['v2_04','v2_09','v2_14']
def prepare(raw):
    import duckdb
    source=download(raw,'v2')
    expected=json.loads((ROOT/'inventory.json').read_text())['v2']['sha256']
    h=hashlib.sha256()
    with source.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):h.update(chunk)
    if h.hexdigest()!=expected:raise ValueError('Source file changed. Audit it before changing the pinned digest.')
    db=duckdb.connect(config={'threads':2,'memory_limit':'1GB'})
    db.execute("SET TimeZone='UTC'")
    db.read_parquet(str(source)).create_view('tape')
    (ROOT/'data').mkdir(exist_ok=True)
    for name in WINDOWS:
        hr=int(name[-2:])
        db.execute("""CREATE OR REPLACE TEMP TABLE raw AS SELECT * FROM tape
        WHERE block_time>=?::TIMESTAMPTZ AND block_time<?::TIMESTAMPTZ""",
            [f'2026-10-07 {hr:02}:00:00+00',f'2026-10-07 {hr+1:02}:00:00+00'])
        clean=db.sql("""SELECT mint, floor(epoch(block_time))::BIGINT AS ts,trade_user AS wallet,
        CASE WHEN ix_name!='sell' THEN 'buy' ELSE 'sell' END AS side,sol_amount/1e9 AS amount_sol,
        virtual_sol_reserves/1e9 AS reserve_sol, (virtual_sol_reserves/1e9)/(virtual_token_reserves/1e6) AS price_sol
        FROM raw WHERE sol_amount>0 AND virtual_sol_reserves>0 AND virtual_token_reserves>0 AND trade_user IS NOT NULL
        AND mint IS NOT NULL AND ix_name IN ('buy','buy_exact_sol_in','buy_exact_quote_in','sell')
        QUALIFY row_number() over(partition by signature,payload_hash order by slot,tx_index)=1
        ORDER BY block_time,slot,tx_index,signature,payload_hash""")
        out=ROOT/'data'/(name+'.csv.gz')
        clean.write_csv(str(out),header=True,compression='gzip')
        print(name,db.sql('select count(*) from raw').fetchall(),db.read_csv(str(out)).aggregate('count(*)').fetchall(),flush=True)
        if db.read_csv(str(out)).aggregate('count(distinct side)').fetchall()[0][0]!=2: raise ValueError('One-sided tape')
        build(name)
if __name__=='__main__':prepare(Path(sys.argv[1] if len(sys.argv)>1 else 'raw'))
