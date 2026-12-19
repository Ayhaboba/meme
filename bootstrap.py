"""Reconstruct the original July training slice. Wallet numbers have mint-local scope."""
import hashlib,sys,json
from pathlib import Path
from sources import download
from oracle import ROOT

def make(raw,out):
    import duckdb
    paths=[]
    inventory=json.loads((ROOT/'inventory.json').read_text())
    for key in ('00016','00017'):
        src=download(raw,key)
        digest=hashlib.sha256()
        with src.open('rb') as f:
            for chunk in iter(lambda:f.read(2**20),b''):digest.update(chunk)
        if digest.hexdigest()!=inventory[key]['sha256']:raise ValueError('July archive changed')
        paths.append(str(src))
    db=duckdb.connect(config={'threads':2,'memory_limit':'2GB'})
    db.read_parquet(paths).create_view('ticks')
    out.parent.mkdir(exist_ok=True,parents=True)
    tape=db.sql("""SELECT mint,floor(epoch(event_time))::BIGINT AS ts,
        CASE WHEN user_wallet='BwWK17cbHxwWBKZkUYvzxLcNQ1YVyaFezduWbtm2de6s' THEN ''
        ELSE CAST(dense_rank() OVER(PARTITION BY mint ORDER BY user_wallet) AS VARCHAR) END AS wallet,
        CASE WHEN is_buy THEN 'buy' ELSE 'sell' END AS side,sol_amount AS amount_sol,
        v_sol_bonding_curve/1e9 AS reserve_sol,price_sol
        FROM ticks WHERE seconds_since_launch BETWEEN 0 AND 80 AND sol_amount>0 AND token_amount>0
        AND price_sol>0 AND v_sol_bonding_curve>0 AND v_tokens_bonding_curve>0
        AND sol_amount/(token_amount*price_sol) BETWEEN .01 AND 100
        ORDER BY mint,event_time,id""")
    tape.write_csv(str(out),compression='gzip',header=True)
    if db.read_csv(str(out)).aggregate('count(*)').fetchall()[0][0]!=1006130:
        raise ValueError('Unexpected training size')
if __name__=='__main__':
    make(Path(sys.argv[1] if len(sys.argv)>1 else 'raw'),ROOT/'data/july.csv.gz')
