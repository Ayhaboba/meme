"""Public archive inventory. Download selected partitions and inspect actual schemas."""
from pathlib import Path
import json,urllib.request,shutil,hashlib,sys
BASE='https://huggingface.co/datasets/'
V2='Slinky21/Pumpfun_v2_dataset/p01_2026-08_to_2026-11/2026-10_d01-12/trade/trade_20261007T152955.parquet'
FILES={'00014':'Slinky21/Pumpfun_Memecoin_Corpus/trades/trades-00014.parquet',
'00016':'Slinky21/Pumpfun_Memecoin_Corpus/trades/trades-00016.parquet',
'00017':'Slinky21/Pumpfun_Memecoin_Corpus/trades/trades-00017.parquet',
'00015':'Slinky21/Pumpfun_Memecoin_Corpus/trades/trades-00015.parquet',
'oct':'pumpdatafun/pump-fun-trades-sample/data/pumpdata-2026-10-15-00003-of-00004.parquet',
'v2':V2,'swap':'biznus1/pumpswap-historical-trades/pumpswap_sample_1hr.parquet',
'cpi':'DataStore/pumpswap-amm-historical-data-sample/pump_swap_cpi_event.parquet'}
def url(key):
    a,b,c=FILES[key].split('/',2)
    return BASE+a+'/'+b+'/resolve/main/'+c
def download(root,key):
    root.mkdir(exist_ok=True,parents=True)
    file=root/(key+'.parquet')
    if not file.exists():
        tmp=file.with_suffix('.tmp')
        with urllib.request.urlopen(url(key),timeout=180) as src,tmp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
        tmp.replace(file)
    return file
def inspect(root):
    import duckdb
    db=duckdb.connect(config={'threads':2,'memory_limit':'1GB'})
    db.execute("SET TimeZone='UTC'")
    results={}
    for key in FILES:
        file=root/(key+'.parquet')
        if not file.exists():continue
        rel=db.read_parquet(str(file))
        col=next(c for c in ('ts','event_time','timestamp','block_time','block_timestamp') if c in rel.columns)
        sql=f'count(*),min("{col}"),max("{col}")'
        if 'mint' in rel.columns: sql+=',count(distinct mint)'
        with file.open('rb') as f:
            sha=hashlib.sha256()
            for chunk in iter(lambda:f.read(2**20),b''):sha.update(chunk)
        results[key]=dict(url=url(key),bytes=file.stat().st_size,sha256=sha.hexdigest(),
            fields=rel.columns,time=col,rows_start_end_mints=rel.aggregate(sql).fetchall()[0])
        print(key,results[key]['rows_start_end_mints'],flush=True)
    Path('inventory.json').write_text(json.dumps(results,indent=2,default=str))
if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else 'raw')
    for key in sys.argv[2:]:download(root,key)
    inspect(root)
