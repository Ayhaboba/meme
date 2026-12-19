"""Adapter for the independently pinned PumpData development partition."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from . import pilot as p

Q = json.loads(Path(__file__).with_name('pumpdata_protocol.json').read_text())
BOUNDS = tuple(s*1000 for s in Q['boundaries_seconds'])
WSOL = 'So11111111111111111111111111111111111111112'


def split_for(t):
    for name, first, last in zip(p.SPLITS, BOUNDS, BOUNDS[1:]):
        if first <= t and t+p.C <= last:
            return name
    return None


def dataset(trade, launch, graduation):
    import pyarrow.parquet as pq
    for name, path in (('trade',trade),('launch',launch),('graduation',graduation)):
        with open(path,'rb') as raw:
            if hashlib.file_digest(raw,'sha256').hexdigest()!=Q['path_hashes'][name]:
                raise ValueError(f'Unpinned input: {name}')
    starts, conflicting = {}, set()
    launch_data=pq.read_table(launch,columns=['ts','slot','idx','mint','quote_mint']).to_pylist()
    for r in launch_data:
        m=r['mint']; t=r['ts']*1000
        if not BOUNDS[0] <= t < BOUNDS[-1]:
            continue
        row=(t,(r['slot'],r['idx']),r['quote_mint'])
        if m in starts and starts[m]!=row:
            conflicting.add(m)
        else:
            starts[m]=row
    ended={}
    for r in pq.read_table(graduation,columns=['ts','mint']).to_pylist():
        m=r['mint'];t=r['ts']*1000
        if m in starts:
            ended[m]=min(t,ended.get(m,t))
    occupied=set(); grouped=defaultdict(dict); blocked=defaultdict(list); counts=Counter()
    keys=['ts','slot','idx','seq','venue','failed','mint','side','sol_lamports','quote_mint','r1','r2']
    for batch in pq.ParquetFile(trade).iter_batches(batch_size=65536,columns=keys):
        c=batch.to_pydict()
        for ts,s,i,j,venue,failed,m,side,sol,quote,x,y in zip(*(c[k] for k in keys)):
            counts['raw_rows']+=1
            if failed or venue!='curve':
                continue
            counts['landed_curve_rows']+=1
            if type(ts) is not int:
                continue
            occupied.add(ts)
            if m not in starts:
                continue
            t=ts*1000; origin, order, native=starts[m]
            if not origin<=t<origin+p.C:
                continue
            if type(s) is int and type(i) is int and (s,i)<order:
                continue
            if quote!=WSOL or side not in ('buy','sell') or not all(p.positive_number(val) for val in (sol,x,y)) or any(type(val) is not int or val<0 for val in (s,i,j)):
                blocked[m].append(t);continue
            k=(t,s,(i,j)); row=(*k,side,sol/1e9,x/y)
            if k in grouped[m] and grouped[m][k]!=row:
                blocked[m].append(t)
            else:
                grouped[m][k]=row
    result, drop, purge = [], Counter(), defaultdict(Counter)
    for mint,(t,_,quote) in sorted(starts.items(),key=lambda z:z[1]):
        name=split_for(t)
        audit_split=None
        if name is None:
            drop['purged_boundary']+=1
            audit_split=next((key for key,lo,hi in zip(p.SPLITS,BOUNDS,BOUNDS[1:]) if lo<=t<hi),'outside')
            purge[audit_split]['excluded_launches']+=1
            if audit_split=='outside' or t+p.C>BOUNDS[-1]:
                purge[audit_split]['outside_full_source']+=1
                continue
        def rejected(reason):
            if audit_split is not None:
                purge[audit_split][reason]+=1
            else:
                drop[reason]+=1
        if quote!=WSOL or mint in conflicting:
            rejected('unproven_source_native_create');continue
        if not p.covered(t,t+60000,occupied) or not p.covered(t+p.A,t+p.C,occupied):
            rejected('sparse_global_tape');continue
        if ended.get(mint,t+p.C)<t+p.C:
            rejected('competing_completion_or_migration');continue
        if blocked[mint]:
            rejected('invalid_or_other_quote_event');continue
        rows=sorted(grouped[mint].values())
        act,grow,reason=p.targets(rows,t)
        if audit_split is not None:
            purge[audit_split]['observed_activity_labels']+=1
            purge[audit_split]['observed_activity_positives']+=act
            purge[audit_split]['conditional_growth_labels']+=int(grow is not None)
            purge[audit_split]['conditional_growth_positives']+=grow or 0
            continue
        if reason:
            drop['growth_'+reason]+=1
        result.append((name,t,p.feature_vector(rows,t),act,grow))
    return result, {'source_rows':dict(counts,launch_index_rows=len(launch_data),launches_in_partition=len(starts)),
              'censorship':dict(drop),'purged_boundary_audit_only':{k:dict(v) for k,v in purge.items()},'empty_global_curve_seconds': sum(x not in occupied for x in range(BOUNDS[0]//1000, BOUNDS[-1]//1000))}
