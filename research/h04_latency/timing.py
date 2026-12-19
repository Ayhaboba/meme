"""Aggregate completed H02 read-only observations, without printing event identities."""
from argparse import ArgumentParser
from collections import Counter
import json
from statistics import median

def summarize(rows):
    if not rows or rows[0].get('k') != 'start' or rows[-1].get('k') != 'end':
        raise ValueError('expected one complete H02 run')
    clock=rows[0]['clock']
    local, verified, queries, decisions = {}, {}, Counter(), 0
    def key(r):
        if r['clock'] != clock:
            raise ValueError('clock-domain mismatch')
        return r['sig'],r['slot'],r['mint']
    for row in rows[1:-1]:
        k=row.get('k')
        if k=='raw':
            identity=key(row)
            if identity in local or not (row['rx']<=row['decoded']<=row['pub']):
                raise ValueError('invalid or duplicate raw timing')
            local[identity]=(row['rx'],row['decoded'],row['pub'])
        elif k=='proof' and row.get('native') and not row.get('non_native'):
            identity=key(row)
            if identity in verified or not row['submitted']<=row['rx']<=row['ready']<=row['pub']:
                raise ValueError('invalid or duplicate proof timing')
            verified[identity]=(row['submitted'],row['rx'],row['ready'],row['pub'])
        elif k=='query':
            queries[row['status']]+=1
        elif k=='tick':
            decisions+=1
    def span(values):
        values=sorted(values)
        n=len(values)
        return dict(n=n,median_ms=median(values)/1e6 if n else None,
                    max_ms=max(values)/1e6 if n else None,
                    p95_ms=values[(95*n+99)//100-1]/1e6 if n>=100 else None)
    matched = [(local[k][0], *v) for k,v in verified.items() if k in local]
    if any(not a <= b for a,b,*_ in matched):
        raise ValueError('proof submitted before receipt')
    return dict(observed_raw=len(local),decision_ticks=decisions,successful_native_documents=len(matched),
                query_counts=dict(queries),
                raw_receive_to_decode=span([d-a for a,d,_ in local.values()]),
                raw_receive_to_publication=span([p-a for a,_,p in local.values()]),
                proof_start_to_complete_http_body=span([r-b for _,b,r,_,_ in matched]),
                raw_receive_to_native_proof_publication=span([p-a for a,*_,p in matched]),
                proof_published_within_one_second=sum(p-a <= 10**9 for a,*_,p in matched),
                not_measured=['data completeness','order inclusion','live execution p50/p95'])

def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('journal')
    args=parser.parse_args()
    with open(args.journal,encoding='utf-8') as stream:
        result=summarize([json.loads(line) for line in stream])
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':
    main()
