"""Read-only Solana feed for a local virtual portfolio. No wallet or signing."""
import asyncio
import base64
from collections import defaultdict,deque
import gzip
import json
import os
from pathlib import Path
import struct
import time
import pumpswap
from model_view import comparison_frame
from launch_risk import LaunchRisk
from launch_scan import LaunchScan
from research.melt_launch_risk.runtime import MeltRuntime
from mamba_view import LiveVolatility, empty as empty_volatility

PROGRAM='6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P'
TAG=bytes([189,219,127,211,78,230,97,238])
WSOL='So11111111111111111111111111111111111111112'
ROOT=Path(__file__).resolve().parent


def address(raw):
    alphabet='123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
    value=int.from_bytes(raw,'big')
    result=''
    while value:
        value,r=divmod(value,58)
        result=alphabet[r]+result
    return '1'*(len(raw)-len(raw.lstrip(b'\0')))+result


def trades(logs,now,received=None,lags=None,*,native_rows=None):
    stack=[]
    for line in logs:
        parts=line.split()
        if len(parts)>=3 and parts[0]=='Program':
            if parts[2]=='invoke':
                stack.append(parts[1])
            elif parts[2] in ('success','failed:') and stack:
                stack.pop()
        if not stack or stack[-1]!=PROGRAM or not line.startswith('Program data: '):
            continue
        try:
            raw=base64.b64decode(line[14:],validate=True)
            if raw[:8]!=TAG:
                continue
            mint,amount,qty,buy,user,ts,x,y=struct.unpack_from('<32sQQ?32sqQQ',raw,8)
            if not x or not y or not amount or not qty or abs(now-ts)>15:
                continue
            # New IDL versions append variable-length instruction and shareholder fields.
            native=False
            if len(raw)>=262:
                name_size=struct.unpack_from('<I',raw,258)[0]
                offset=262+name_size+1+32
                if len(raw)>=offset+4:
                    size=struct.unpack_from('<I',raw,offset)[0]
                    pos=offset+4+34*size
                    if pos+32>len(raw) or address(raw[pos:pos+32]) not in (WSOL,'1'*32):
                        continue
                    native=True
            if lags is not None:lags.append(1000*(received-ts))
            mint_key,tick=address(mint),(now,address(user),buy,amount/1e9,x/1e9,y/1e6)
            # Keep the existing chart and order-admission feeds unchanged.
            # Shadow features accept only rows with a well-formed explicit native quote field.
            if native and native_rows is not None:native_rows.append((mint_key,tick))
            yield mint_key,tick
        except (ValueError,struct.error):
            continue


snapshot = b'{}'


def validate_mint(value):
    alphabet='123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz'
    value=value.strip()
    if not 32 <= len(value) <= 44 or any(ch not in alphabet for ch in value):
        raise ValueError('Нужен адрес mint Solana в Base58, 32–44 символа.')
    n=0
    for ch in value:
        n=n*58+alphabet.index(ch)
    if len(value)-len(value.lstrip('1'))+(n.bit_length()+7)//8 != 32:
        raise ValueError('Адрес должен декодироваться в 32 байта.')
    return value


from agent import Agent,Networks
from controls import apply,configure,paper_capital,validate,limits as SETTING_LIMITS
from threading import Lock
from calibration import Shadow
from oracle import features, FEATURES
import hashlib
import uuid

class CapitalLocked(ValueError):
    pass

class Monitor:
    def __init__(self,target=None,limit=None,wait_shadow=None):
        self.agents={20:Agent(Networks(),limit,paper_policy='strict_one_position'),
                     100:Agent(Networks(ROOT/'usd100'),limit,scale=5,paper_policy='strict_one_position')}
        self.settings_lock=Lock()
        self.a=self.agents[20]
        self.shadows={k:Shadow() for k in self.agents}
        self.target=target
        self.wait_shadow=wait_shadow
        self.bars=deque(maxlen=20000)
        self.lags=deque(maxlen=5000)
        self.speeds=deque(maxlen=500)
        self.shadow=Shadow()
        self.status='Подключение'
        self.count=0
        self.last=0
        self.diagnostics=dict(notifications=0, pump_events=0, target_events=0, last_notification=None, last_error=None)
        self.diagnostics.update(amm_events=0, amm_buy=0, amm_sell=0, amm_pending_pools=0,
            amm_lookup_errors=0, amm_unverified_dropped=0, amm_other_pools=0, amm_lookup_status=None, amm_other_pool_trades=0, amm_pool=None)
        self.amm=None
        self.comparison=None
        self.volatility=LiveVolatility(target)
        self.launch_risk=LaunchRisk(target)
        self.launch_scan=None  # initialized only by real live subscription
        self.logpath=None
        if target:
            folder=Path(os.environ.get('CENTED_SESSION_DIR',ROOT/'data'/'sessions'))
            folder.mkdir(parents=True,exist_ok=True)
            self.logpath=folder/(str(time.time_ns())+'_'+target+'.jsonl')
            weights={}
            for profile,folder in [(20,ROOT),(100,ROOT/'usd100')]:
                weights[str(profile)]={name:hashlib.sha256((folder/(name+'.npz')).read_bytes()).hexdigest() for name in ('multi','entry','exit')}
                candidate=folder/'exit60.b64'
                if os.environ.get('CENTED_EXIT60')=='1':
                    weights[str(profile)]['exit60']=hashlib.sha256(candidate.read_bytes()).hexdigest()
            self.weight_hashes=weights
            self.write_log(dict(type='session',schema=1,session_id=uuid.uuid4().hex,mint=target,created_ns=time.time_ns(),feature_names=FEATURES,weights_sha256=weights))
            print('Журнал решений',self.logpath,flush=True)

    def write_log(self,record):
        if self.logpath:
            with self.logpath.open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')

    @staticmethod
    def capital_editable(a):
        return not (a.book or a.p or a.unresolved or a.locked) and a.cash==a.start and a.peak==a.start

    def settings_view(self,c):
        return {**c,'capital':self.agents[c['profile']].start,'limits':SETTING_LIMITS,
                'accounts':{k:dict(start=a.start,cash=a.cash,peak=a.peak,locked=a.locked,
                                   model_sizes=a.sizes,editable=self.capital_editable(a),
                                   occupied=a.p is not None or a.unresolved is not None)
                            for k,a in self.agents.items()}}

    def change_settings(self,changes):
        if not isinstance(changes,dict):raise ValueError('Ожидается объект настроек.')
        changes=changes.copy()
        has_capital='capital' in changes
        value=paper_capital(changes.pop('capital')) if has_capital else None
        validate(changes)
        with self.settings_lock:
            c=configure({})
            a=self.agents[changes.get('profile',c['profile'])]
            if has_capital and value!=a.start:
                if not self.capital_editable(a):
                    raise CapitalLocked('Стартовый капитал уже использован. Счёт, журнал и позиции сохранены; для другого старта сначала завершите текущую демосессию и явно запустите новую.')
                a.start=a.cash=a.peak=value
            return self.settings_view(configure(changes))

    def advance(self,t,bucket,*,chart_bucket=None,curve_clock=None,vol_rows=()):
        with self.settings_lock:
            self._advance(t,bucket,chart_bucket,curve_clock,vol_rows)

    def _advance(self,t,bucket,chart_bucket,curve_clock,vol_rows):
        start=time.perf_counter()
        if self.amm:
            self.amm.poll()
            if self.amm.count and not self.diagnostics.get('amm_announced'):
                self.diagnostics['amm_announced']=True
                print('Первый проверенный обмен PumpSwap:',self.target,'· только наблюдение',flush=True)
        amm_mode=bool(self.amm and self.amm.count)
        c=configure({})
        for a in self.agents.values():
            apply(a,c)
            if amm_mode: a.paused=True  # finish pre-existing curve positions by curve rules only
            a.live(t,bucket)
        self.a=self.agents[c['profile']]
        self.shadow=self.shadows[c['profile']]
        if self.wait_shadow:
            observed=time.monotonic_ns()
            if amm_mode:
                self.wait_shadow.queue_event('offline')
            elif (self.status=='На связи' and self.a.entry_wait==(t,self.target)
                  and 0 <= time.time()-t < 2 and bucket.get(self.target)):
                import numpy as np
                from research.feedback_train.feedback import digest
                values=np.asarray(features(list(self.a.windows[self.target]),t),dtype='f').tolist()
                self.wait_shadow.queue_event('decision',(observed,values,
                    digest(self.weight_hashes[str(c['profile'])]),digest(FEATURES),c['profile']))
            else:
                self.wait_shadow.queue_event('watermark')
        self.speeds.append(1000*(time.perf_counter()-start))
        for key,a in self.agents.items():
            sh=self.shadows[key]
            sh.observe(t,bucket)
            if a.last and a.last['t']==t:sh.forecast(t,a.last['mint'],a.last['fill'])
        f=self.a.last
        if self.logpath:
            records={}
            rows=bucket.get(self.target,[])
            for profile,a in self.agents.items():
                prediction=None
                feature_values=None
                if rows:
                    feature_values=features(list(a.windows[self.target]),t)
                    import numpy as np
                    pred,prior=a.nets.forecast(np.asarray([feature_values],dtype='f'))
                    prediction={'multi':pred[0].tolist(),'entry':prior[0].tolist()}
                p=a.p
                records[str(profile)]={'action':a.note,'events':a.events,'features':feature_values,
                    'prediction':prediction,'selected':a.last if a.last and a.last['t']==t else None,
                    'position':None if not p else {k:p.get(k) for k in ('mint','size','due','buy','exit_due','deadline')},
                    'review':p['rec']['reviews'][-1] if p and p['rec']['reviews'] and p['rec']['reviews'][-1]['t']==t else None,
                    'summary':a.summary()}
            if rows and not amm_mode:
                self.comparison=comparison_frame(self.target,t,records,self.agents)
            self.write_log(dict(type='tick',t=t,recorded_ns=time.time_ns(),status=self.status,config=dict(c,capital=self.agents[c['profile']].start),
                trades=[list(r) for r in rows],profiles=records,curve_clock=curve_clock))

        # Observational candles use original receive-time rows, never proof counts.
        for m,rows in (bucket if chart_bucket is None else chart_bucket).items():
            self.count+=len(rows)
            self.last=t
            prices=[r[-2]/r[-1]*1e9 for r in rows]
            self.bars.append((m,[t,prices[-1],prices[0],max(prices),min(prices),sum(r[3] for r in rows)]))
        focus=self.target or (self.a.p or {}).get('mint') or (self.a.book[-1]['mint'] if self.a.book else (f or {}).get('mint'))
        focus_kind='selected_or_policy' if focus else 'last_observation'
        if not focus and self.bars: focus=self.bars[-1][0]  # visible ahead of any policy-eligible row
        def median(v):return sorted(v)[len(v)//2] if v else None
        global snapshot
        data=dict(config=self.settings_view(c),status=self.status,t=t,last=self.last,focus=focus,note=self.a.note,summary=self.a.summary(),
            trades=self.count,book=self.a.book[-100:],points=[b for m,b in self.bars if m==focus],
            comparison=self.comparison,target=self.target,market_source='Pump.fun',focus_kind=focus_kind,chart_semantics='observation_not_execution',prediction=f,lag=median(self.lags),compute=median(self.speeds),shadow=self.shadow.report(),diagnostics=self.diagnostics)
        prices=[r[-2]/r[-1]*1e9 for r in vol_rows]
        bar=([t,prices[-1],prices[0],max(prices),min(prices),sum(r[3] for r in vol_rows),len(prices)]
             if prices else None)
        data['cryptomamba_ssm']=self.volatility.step(t,bar,online=self.status=='На связи',
                                                      valid_venue=not amm_mode,now=time.time())
        data['launch_risk']=self.launch_risk.snapshot(t,online=self.status=='На связи',valid_venue=not amm_mode)
        if self.launch_scan is not None:
            data['launch_scan']=self.launch_scan.snapshot(t)
        if self.wait_shadow: data['diagnostics']['wait_shadow']=self.wait_shadow.diagnostic
        if amm_mode:
            data.update(market_source='PumpSwap',points=self.amm.points(),trades=self.amm.count,
                        last=self.amm.last,note='Наблюдение: модель только для кривой',prediction=None,comparison=None)
        snapshot=json.dumps(data,allow_nan=False).encode()
        if self.a.events:print(t,self.a.events,flush=True)

async def run(target=None,limit=None,record=False,monitor=None):
    from websockets.asyncio.client import connect
    import csv
    from research.causal_clock.live import LiveQuotes, finalized_lookup, trusted_transport
    mon=monitor if monitor is not None else Monitor(target,limit)
    endpoint=os.environ.get('SOLANA_WS','wss://api.mainnet-beta.solana.com')
    if target: mon.amm=pumpswap.Market(target,endpoint,mon.diagnostics)
    http_endpoint=pumpswap.http_endpoint(endpoint)
    commitment=os.environ.get('CENTED_CURVE_COMMITMENT','confirmed')
    if commitment not in ('confirmed','finalized'): raise ValueError('CENTED_CURVE_COMMITMENT: confirmed or finalized')
    melt=MeltRuntime.load()
    mon.launch_scan=LaunchScan(commitment=commitment,target=target,scorer=melt if melt.model or record else None)
    trusted=trusted_transport(endpoint,'wss','ws') and trusted_transport(http_endpoint,'https','http')
    quotes=LiveQuotes(lambda sig:finalized_lookup(http_endpoint,sig),trusted=trusted)
    loop=asyncio.get_running_loop()
    mon.diagnostics['curve_quote_gate']={'commitment':commitment,'proof':'independent_finalized_SOL','observed':0,'admitted':0,'rejected':0}
    subscription=dict(jsonrpc='2.0',id=1,method='logsSubscribe',
                      params=[{'mentions':[target or PROGRAM]},{'commitment':commitment}])
    print('Подписка Solana:', 'mint '+target if target else 'Pump.fun', '· подтверждение '+commitment,flush=True)
    seen=set()
    recent=deque()
    bucket=defaultdict(list)
    vol_rows=[]
    second=int(time.time())
    if record:
        (ROOT/'data').mkdir(exist_ok=True)
        path=ROOT/'data'/f'capture_{time.time_ns()}.csv.gz'
        with gzip.open(path,'xt') as out:
            csv.writer(out).writerow(['mint','ts','wallet','side','amount_sol','reserve_sol','price_sol'])
        clockpath=path.with_name(path.name.replace('.csv.gz','.curveclock.jsonl.gz'))
        scanpath=path.with_name(path.name.replace('.csv.gz','.launch-scan.jsonl'))
        def record_launch(frame):
            with scanpath.open('a',encoding='utf-8') as out:
                out.write(json.dumps(frame,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
        mon.launch_scan.record=record_launch
        print('Запись',path,'· часы',clockpath,flush=True)
        print('Журнал окон MELT:',scanpath,flush=True)
    def advance():
        nonlocal second
        while second<int(time.time()):
            eligible,trace=quotes.close_tick(second)
            diag=mon.diagnostics['curve_quote_gate']
            diag.update(quotes.total)
            diag.update(last_rejected=trace['rejected'],rejection_totals=dict(quotes.reasons),
                        proof_requests=quotes.proof_stats(),candidate_rate=quotes.candidate_rates(),clock_id=quotes.clock.run_id)
            mon.advance(second,eligible,chart_bucket=bucket,curve_clock=trace,vol_rows=vol_rows)
            if record and (trace['observed'] or trace['followups']):
                with gzip.open(clockpath,'at',encoding='utf-8') as out:
                    out.write(json.dumps(dict(t=second,curve_clock=trace),separators=(',',':'))+'\n')
            if bucket and record:
                with gzip.open(path,'at') as out:
                    csv.writer(out).writerows((m,t,w,'buy' if b else 'sell',v,x,x/y) for m,rows in bucket.items() for t,w,b,v,x,y in rows)
            bucket.clear()
            vol_rows.clear()
            second+=1
    backoff=2
    while True:
        try:
            async with connect(endpoint,open_timeout=12,max_size=2**22) as ws:
                await ws.send(json.dumps(subscription))
                reply=json.loads(await asyncio.wait_for(ws.recv(),12))
                if reply.get('id')!=1 or type(reply.get('result')) is not int: raise RuntimeError('Подписка отклонена')
                subscription_id=reply['result']
                advance()
                mon.status='На связи'
                connected_at=int(time.time())
                mon.volatility.reset(connected_at=connected_at)
                mon.launch_risk.reset(connected_at=connected_at)
                if mon.launch_scan is not None: mon.launch_scan.connect(connected_at)
                if mon.wait_shadow: mon.wait_shadow.queue_event('online')
                print('Подписка подтверждена. Ожидание обменов '+('Pump.fun или PumpSwap (SOL).' if target else 'Pump.fun.'),flush=True)
                backoff=2
                while True:
                    try:
                        raw=await asyncio.wait_for(ws.recv(),1)
                        rx=quotes.clock.stamp()
                        received=time.time()  # before JSON/IDL parsing; wall for chart labels only
                        monotonic_received=rx[1]
                        message=json.loads(raw)
                    except asyncio.TimeoutError:
                        advance()
                        continue
                    advance()
                    if message.get('method')!='logsNotification' or message.get('params',{}).get('subscription')!=subscription_id:
                        print('Неожиданное сообщение подписки RPC.',flush=True)
                        continue
                    data=message['params']['result']['value']
                    mon.diagnostics['notifications']+=1
                    mon.diagnostics['last_notification']=int(received)
                    sig=data['signature']
                    if data['err'] is not None or sig in seen:continue
                    seen.add(sig)
                    recent.append(sig)
                    if len(recent)>50000:seen.remove(recent.popleft())
                    if mon.amm:
                        context=message['params']['result'].get('context',{})
                        slot=context.get('slot')
                        if isinstance(slot,int) and slot>=0:
                            for event in pumpswap.events(data.get('logs') or [],received):
                                mon.diagnostics['amm_events']+=1
                                mon.amm.push(event,received,slot)
                    selected=[]
                    native_rows=[] if target or mon.launch_scan is not None else None
                    for mint,tick in trades(data['logs'],second,received,mon.lags,native_rows=native_rows):
                        mon.diagnostics['pump_events']+=1
                        if target is None or mint==target:
                            mon.diagnostics['target_events']+=1
                            bucket[mint].append(tick)
                            selected.append((mint,tick))
                            if mon.diagnostics['target_events']==1: print('Первый обмен получен:',mint,flush=True)
                    if target and native_rows:vol_rows.extend(tick for mint,tick in native_rows if mint==target)
                    if target:
                        mon.launch_risk.ingest(second,sig,message['params']['result'].get('context',{}).get('slot'),native_rows or (),data.get('logs') or ())
                    if mon.launch_scan is not None:
                        mon.launch_scan.packet(sig,message['params']['result'].get('context',{}).get('slot'),second,
                                               data.get('logs') or (),native_rows=native_rows or ())
                    if selected:
                        decoded=quotes.clock.stamp()  # after full IDL decode, not merely JSON parsing
                        packet=(rx[1],int(received),message['params']['result'].get('context',{}).get('slot'),sig,data['logs'])
                        quotes.add(loop,selected,packet,rx,decoded)
                    if mon.wait_shadow and (selected or any(PROGRAM in line for line in data.get('logs',[]))):
                        mon.wait_shadow.queue_event('quote',(monotonic_received,int(received),
                            message['params']['result'].get('context',{}).get('slot'),sig,data['logs']))
        except asyncio.CancelledError:
            if mon.launch_scan is not None:
                mon.launch_scan.disconnect()
                mon.launch_scan.snapshot(int(time.time()))
            quotes.shutdown()
            raise
        except Exception as exc:
            quotes.disconnect()
            if mon.wait_shadow: mon.wait_shadow.queue_event('offline')
            mon.status='Переподключение'
            mon.volatility.reset()
            mon.launch_risk.reset()
            if mon.launch_scan is not None: mon.launch_scan.disconnect()
            # The last published number must disappear as soon as the disconnect is known.
            global snapshot
            if snapshot:
                frame=json.loads(snapshot)
                if 'cryptomamba_ssm' in frame:
                    frame['cryptomamba_ssm']=empty_volatility('Подписка оборвалась. Собираем новое окно.', 'stale')
                    frame['launch_risk']=mon.launch_risk.snapshot(int(time.time()),online=False)
                    if mon.launch_scan is not None: frame['launch_scan']=mon.launch_scan.snapshot(int(time.time()))
                    snapshot=json.dumps(frame,allow_nan=False).encode()
            mon.diagnostics['last_error']=type(exc).__name__  # Exception text can contain a private endpoint URL.
            for a in mon.agents.values():a.windows.clear()
            for sh in mon.shadows.values():sh.wait.clear()
            bucket.clear()
            vol_rows.clear()
            print('Ошибка потока:',mon.diagnostics['last_error'],flush=True)
            for _ in range(backoff):
                await asyncio.sleep(1)
                advance()
            backoff=min(60,backoff*2)
