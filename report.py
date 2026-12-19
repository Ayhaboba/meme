"""Small public report generated from the replay. Never publish raw wallet data."""
from pathlib import Path
import json
root=Path(__file__).resolve().parent/'reports'
def read(key):return json.loads((root/(key+'.json')).read_text())
def group(d):
    r={}
    for policy in ('rolling','late','hard15','noPriorGate'):
        r[policy]={k:sum(h[policy][k] for h in d.values()) for k in ('signals','filled','wins','missing','changed','above15','net')}
    r['same_entries']={k:sum(h['rolling']['same_entries'][k] for h in d.values()) for k in ('adaptive','initial','fixed5','fixed10','oracle15')}
    r['reverse']=[]
    for i in range(6):
        rows=[h['reverse'][i] for h in d.values()]
        total=sum(v['matched'] for v in rows)
        diff={k:sum(v['matched']*v['differences'].get(k,0) for v in rows)/max(1,total)
              for v in rows for k in v['differences']}
        r['reverse'].append(dict(minimum=rows[0]['minimum'],count=sum(v['count'] for v in rows),matched=total,diff=diff))
    return r
def generate():
    a=read('audit')
    data=[read('summary'),read('holdout')]
    result=dict(single=a['single_account'],explore=group(data[0]),holdout=group(data[1]),control={})
    result['hours']={name:dict(rows=v['rows'],available=v['available'],net=v['rolling']['net']) for d in data for name,v in d.items()}
    for key in ('ranked','random','repeat','diverse','shadow'):
        rows=[h[key] for h in a['hours'].values()]
        n=sum(r['n'] for r in rows)
        result['control'][key]={k:sum(r[k] for r in rows) if k in ('n','fills','wins','missing') else
            sum(r[k]*r['n'] for r in rows)/n for k in rows[0]}
    (root/'results.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':generate()
