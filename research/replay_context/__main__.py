"""Build a self-contained descriptive July chart, separate from the replay engine.

Only the exact V1 July 00016 hash is accepted. The full tape changes the chart,
never previous decisions or fills. Input source rows are not shipped.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import floor, isfinite
from pathlib import Path
import re

ARCHIVE_SHA256 = 'db90859dbd371141a6e8c2f673d478462ef79da2ace6a1bcfa6fa06e91c2a9a0'
ARCHIVE_URL = ('https://huggingface.co/datasets/Slinky21/Pumpfun_Memecoin_Corpus/resolve/'
               '13bec2bf3089d56d50c35e602616d1b993bb37f5/trades/trades-00016.parquet')
CANDIDATE = 'CCb63ek5VWjhBMuNQpZ1CBqZqx95YYLprh6gyLYDpump'
ENC = re.compile(r'[1-9A-HJ-NP-Za-km-z]{32,44}')
TEMPLATE = Path(__file__).with_name('viewer.html')
PLOT = '<!--INLINE_DATA-->'
SOURCE_ID = 'pumpdev'
LABELS = {'decision':'Сигнал входа', 'buy':'Покупка · демо', 'sell':'Продажа · демо',
          'unknown':'Выход не оценён', 'timeout':'Вход не исполнен'}


def pin(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    if h.hexdigest() != ARCHIVE_SHA256:
        raise ValueError('источник не совпадает с закреплённым июльским архивом')


def iso(ts):
    return datetime.fromtimestamp(ts,timezone.utc).isoformat()


def marks_from_lines(lines):
    marks = defaultdict(list)
    for line in lines:
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get('schema') != 'meme.replay-event.v1' or r.get('tier') != 'archive_proxy':
            raise ValueError('ожидаются события именно июльского архивного прогона, не live/синтетика')
        if r.get('kind') == 'quote':
            continue
        policy, kind, reason = r['policy'],r['kind'],r['reason']
        if policy not in ('candidate','random','wait') or kind not in LABELS:
            raise ValueError('неизвестный тип действия или политика')
        if kind == 'decision' and reason not in ('attempt','wait'):
            continue
        m,t = r['mint'],r['time_s']
        if not ENC.fullmatch(m) or type(t) is not int:
            raise ValueError('отсутствуют исходный mint или секундная отметка')
        if r.get('source_clock') != 'archive_event_s':
            raise ValueError('архивное действие не на шкале записи')
        v = r['value']
        ev = r.get('effective_value')
        if kind in ('buy','sell'):
            if (r.get('unit') != 'SOL/token' or r.get('effective_unit') != 'SOL/token'
                    or type(v) not in (int,float) or not isfinite(v) or v <= 0
                    or type(ev) not in (int,float) or not isfinite(ev) or ev < 0):
                raise ValueError('некорректная цена архивного исполнения')
        elif v is not None or r.get('unit') is not None or ev is not None:
            raise ValueError('решение или отсутствие цены не получают фиктивную цену')
        marks[m].append(dict(t=t,policy=policy,kind=kind,label='WAIT · без сделки' if policy=='wait' else LABELS[kind],
                             v=v*1e9 if v is not None else None,eff=ev*1e9 if ev is not None else None,
                             key=r['event_id']))
    for vv in marks.values():
        vv.sort(key=lambda m:(m['t'], m['key']))
        if len(vv) != len({m['key'] for m in vv}):
            raise ValueError('повтор идентификатора события прогона')
    return marks


def observations(db, mint):
    rows = db.execute('''
      select epoch(event_time), id, tx_signature, seconds_since_launch, is_buy, sol_amount,
             token_amount, price_sol, v_sol_bonding_curve, v_tokens_bonding_curve, curve_pct_depleted, source
        from tick where mint=? order by event_time,id
      ''',[mint]).fetchall()
    good=[]; unique=set()
    for t,i,signature,age,b,vol,tokens,price,x,y,dep,src in rows:
        if (not signature or b is None or src != SOURCE_ID or
                not all(type(v) in (float,int) and isfinite(v) and v > 0
                        for v in (t,vol,tokens,price,x,y))):
            continue
        if not .01 <= vol/(tokens*price) <= 100:
            continue
        if not .999999 <= price/(x/y/1000) <= 1.000001:
            continue
        if signature in unique:
            raise ValueError('повтор сигнатуры у отображаемого mint: проверьте зерно вручную')
        unique.add(signature)
        flag = dep is None or not isfinite(dep) or not 0 <= dep <= 100
        good.append((t,i,age,b,vol,price,flag))
    return good,len(rows)-len(good)


def seconds(rows):
    out=[]
    for t,_,_,b,v,p,flag in rows:
        cut=floor(t)
        if out and out[-1][0]==cut:
            a=out[-1]
            a[2]=max(a[2],p); a[3]=min(a[3],p); a[4]=p
        else:
            a=[cut,p,p,p,p,0.,0.,0,0]
            out.append(a)
        a[5 if b else 6] += v
        a[7]+=1
        a[8]+=int(flag)
    for a in out:
        for i in range(1,5):
            a[i] *= 1e9
        for i in range(1,7):
            a[i] = float(format(a[i],'.15g'))
    return out


def describe(rows):
    t0,t1 = rows[0][0],rows[-1][0]
    occupied = len({floor(x[0]/15) for x in rows})
    span = t1-t0
    return dict(records=len(rows),start=floor(t0),finish=floor(t1)+1,span=span,
                covered15=occupied,total15=floor(t1/15)-floor(t0/15)+1,
                longestGap=max((b[0]-a[0] for a,b in zip(rows,rows[1:])),default=0),
                volume=sum(r[4] for r in rows),flags=sum(r[6] for r in rows),
                normalized=sum(0<=r[2]<=80 for r in rows if r[2] is not None))


def case(mint, name, rows, rejected, marks):
    stats = describe(rows)
    mark_found = {(floor(t),p*1e9) for t,_,_,_,_,p,_ in rows}
    for m in marks:
        if m['v'] is not None and not any(
                n==m['t'] and abs(p-m['v']) <= m['v']*1e-12 for n,p in mark_found):
            raise ValueError('цена исполнения не сопоставилась с исходным тиком')
    first_with_age=next((r for r in rows if r[2] is not None), None)
    if first_with_age is None:
        raise ValueError('в исходной ленте отсутствует возраст для границы прогона')
    cutoff = first_with_age[0] - first_with_age[2] + 80
    later = {}
    for m in marks:
        if m['kind']=='unknown':
            t=next((r[0] for r in rows if floor(r[0])>m['t']),None)
            if t:
                later[m['key']] = iso(t)
    return dict(mint=mint,name=name,stats=stats,bounds=[stats['start'],stats['finish']],
                cutoff=cutoff,bars=seconds(rows),markers=marks,rejected=rejected,after=later)


def select_mints(db, marks):
    random_cases=[]
    for mint, es in marks.items():
        if not any(r['policy']=='random' and r['kind']=='sell' for r in es):
            continue
        rows, rejected = observations(db,mint)
        if not rows:
            continue
        info=describe(rows)
        if 300<=info['span']<=1800 and len(rows)>=60 and info['flags'] == 0:
            random_cases.append((info['covered15']/info['total15'],info['covered15'],len(rows),
                                 mint,rows,rejected,info))
    if not random_cases:
        raise ValueError('нет подходящего mint с ≥5 минутами истории у исходного случайного контроля')
    return sorted(random_cases,key=lambda x:(-x[0],-x[1],-x[2],x[3]))


def data(parquet, marker_path):
    import duckdb
    pin(parquet)
    db=duckdb.connect(config={'threads':2,'memory_limit':'1GB'})
    db.read_parquet(str(parquet)).create_view('tick')
    with Path(marker_path).open(encoding='utf-8') as f:
        marks=marks_from_lines(f)
    c=marks.get(CANDIDATE,[])
    if not any(m['policy']=='candidate' and m['kind']=='unknown' for m in c):
        raise ValueError('не найден исходный незакрытый эпизод кандидата; расширьте экспорт')
    ranking = select_mints(db, marks)
    _,_,_,winner,rr,bad,_ = ranking[0]
    # The candidate is its original mint, never selected by a subsequent price or return.
    cr,cbad=observations(db,CANDIDATE)
    if not cr:
        raise ValueError('mint кандидата отсутствует в источнике')
    return dict(schema='meme.full-context.v1', cases=[
        case(winner,'Контроль · покупки и продажи',rr,bad,marks[winner]),
        case(CANDIDATE,'Кандидат · неизвестный выход',cr,cbad,c)],
        ranked=[dict(mint=x[3], **x[-1]) for x in ranking],
        source=ARCHIVE_URL,sha=ARCHIVE_SHA256)


def page(d):
    html=TEMPLATE.read_text(encoding='utf-8')
    if html.count(PLOT)!=1:
        raise ValueError('повреждён шаблон')
    payload=json.dumps(d,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    code=TEMPLATE.with_suffix('.js').read_text(encoding='utf-8')
    if html.count('<!--INLINE_JS-->')!=1:
        raise ValueError('нет места для скрипта в шаблоне')
    return html.replace('<!--INLINE_JS-->',code).replace(PLOT,payload)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parquet',type=Path,required=True,help='pinned Slinky21 trades-00016.parquet')
    parser.add_argument('--replay-jsonl',type=Path,required=True,help='full output of research.july_replay --events')
    parser.add_argument('--output',type=Path,required=True,help='new self-contained HTML file')
    opts=parser.parse_args()
    if opts.output.exists():
        parser.error('цель уже существует')
    try:
        d=data(opts.parquet,opts.replay_jsonl)
        with opts.output.open('x',encoding='utf-8') as w:
            w.write(page(d))
        print(json.dumps({k:v if k!='cases' else [
              {a:b for a,b in c.items() if a not in ('markers','bars')} for c in v]
              for k,v in d.items()},ensure_ascii=False,indent=2))
    except (ValueError,OSError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
