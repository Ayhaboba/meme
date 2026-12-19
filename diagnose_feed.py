"""Summarize on-chain programs and event tags for a mint, without storing transactions."""
import asyncio, json, os, sys
from collections import Counter
from base64 import b64decode
from websockets.asyncio.client import connect
from feed import validate_mint,PROGRAM,TAG
import pumpswap

async def diagnose(mint):
    url=os.environ.get('SOLANA_WS','wss://api.mainnet-beta.solana.com')
    programs=Counter(); tags=Counter(); errors=0; count=0
    async with connect(url,open_timeout=12,max_size=2**22) as ws:
        await ws.send(json.dumps({'jsonrpc':'2.0','id':1,'method':'logsSubscribe','params':[{'mentions':[mint]},{'commitment':'confirmed'}]}))
        reply=json.loads(await asyncio.wait_for(ws.recv(),12))
        if 'result' not in reply: raise RuntimeError('Подписка отклонена: '+str(reply))
        print('Подписка активна. Наблюдаю 30 секунд…',flush=True)
        until=asyncio.get_running_loop().time()+30
        while True:
            left=until-asyncio.get_running_loop().time()
            if left<=0:break
            try: msg=json.loads(await asyncio.wait_for(ws.recv(),left))
            except asyncio.TimeoutError:break
            if 'params' not in msg:continue
            v=msg['params']['result']['value']; count+=1
            if v.get('err') is not None:errors+=1;continue
            stack=[]
            for line in v.get('logs',[]):
                parts=line.split()
                if len(parts)>=3 and parts[0]=='Program':
                    if parts[2]=='invoke':
                        stack.append(parts[1]);programs[parts[1]]+=1
                    elif parts[2] in ('success','failed:') and stack:stack.pop()
                if stack and line.startswith('Program data: '):
                    try:
                        raw=b64decode(line[14:],validate=True)
                        tags[(stack[-1],raw[:8].hex())]+=1
                    except ValueError:pass
    print('Уведомления:',count,'ошибки транзакций:',errors)
    print('Программы:')
    for key,n in programs.most_common(15):print(key,n)
    print('События (программа, discriminator, количество):')
    for (program,tag),n in tags.most_common(20):print(program,tag,n)
    print('Кривая Pump.fun:',PROGRAM,'событие',TAG.hex())
    print('PumpSwap:',pumpswap.PROGRAM,'BuyEvent',tags[pumpswap.PROGRAM,pumpswap.BUY.hex()],
          'SellEvent',tags[pumpswap.PROGRAM,pumpswap.SELL.hex()])
    print('Счётчики типов событий не доказывают принадлежность mint. В --live пара проверяется по HTTP RPC.')

if __name__=='__main__':
    try:asyncio.run(diagnose(validate_mint(sys.argv[1])))
    except (ValueError,IndexError) as e:raise SystemExit('Передай адрес mint после --diagnose') from e
    except Exception as e:raise SystemExit(f'Ошибка диагностики: {type(e).__name__}: {e}') from e
