"""Optional downloader: early July parser smoke. Requests only the footer and two column chunks."""
import collections
import hashlib
import tempfile
import urllib.request
from datetime import timezone
from pathlib import Path

URL = ('https://huggingface.co/datasets/Slinky21/Pumpfun_Memecoin_Corpus/resolve/'
       '13bec2bf3089d56d50c35e602616d1b993bb37f5/trades/trades-00011.parquet')
SIZE=344056976
SLICE_SHA='fb72ec8eb54c0f34eeca6c2d4f3fe44644c686b542146e693618121a8b545ed2'


def smoke():
    import pyarrow.parquet as pq
    h=hashlib.sha256(); nbytes=0
    def segment(start,end):
        nonlocal nbytes
        req=urllib.request.Request(URL+f'?slice={start}-{end}',headers={'Range':f'bytes={start}-{end}'})
        with urllib.request.urlopen(req,timeout=45) as r:
            if r.status!=206 or r.headers.get('Content-Range','')!=f'bytes {start}-{end}/{SIZE}':
                raise ValueError('server did not return the exact bounded range')
            data=r.read(end-start+2)
        if len(data)!=end-start+1: raise ValueError('bad byte range')
        nbytes+=len(data);h.update(data);return data
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'partial.parquet'
        with open(path,'wb') as f:
            f.write(b'PAR1');f.truncate(SIZE);f.seek(SIZE-65536);f.write(segment(SIZE-65536,SIZE-1))
        p=pq.ParquetFile(path);g=p.metadata.row_group(0);needed=['event_time','is_buy']
        with open(path,'r+b') as f:
            for i in range(g.num_columns):
                c=g.column(i)
                if c.path_in_schema not in needed: continue
                start=c.dictionary_page_offset or c.data_page_offset;f.seek(start)
                f.write(segment(start,start+c.total_compressed_size-1))
        if h.hexdigest()!=SLICE_SHA: raise ValueError('partial bytes differ from frozen smoke sample')
        q=pq.ParquetFile(path).read_row_group(0,columns=needed)
        times=q['event_time'].to_pylist();freq=collections.Counter(q['is_buy'].to_pylist())
        return {'rows':len(times),'bounds_utc':[t.astimezone(timezone.utc).isoformat() for t in (min(times),max(times))],
                'buy':freq[True],'sell':freq[False],'bytes_read':nbytes,'slice_sha256':h.hexdigest()}


if __name__=='__main__':
    print(smoke())
