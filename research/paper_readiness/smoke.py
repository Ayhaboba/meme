"""Start the shipped user CLI on loopback. Generates NO market events. Bounded."""
import asyncio
import http.client
import json
import os
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

if __package__:
    from .check import ROOT, audit, freeze
else:
    from check import ROOT, audit, freeze

SYNTHETIC_MINT='1'*31+'2'


async def smoke():
    # Resolve before ever invoking run.sh. A missing dependency is a hard failure;
    # the fixture must not start a package download.
    import numpy  # noqa: F401
    from websockets.asyncio.server import serve
    from websockets.asyncio.client import connect  # noqa: F401
    sessions=[]
    async def ws_handler(ws):
        msg=json.loads(await asyncio.wait_for(ws.recv(),4))
        expected=[{'mentions':[SYNTHETIC_MINT]},{'commitment':'confirmed'}]
        if msg.get('method')!='logsSubscribe' or msg.get('params')!=expected:
            await ws.close(1008,'unrecognized observation'); return
        sessions.append(msg['method'])
        await ws.send(json.dumps(dict(jsonrpc='2.0',id=msg['id'],result=5)))
        if len(sessions)==1:
            await asyncio.sleep(1.3); await ws.close(1001,'controlled disconnect')
        else:
            await ws.wait_closed()

    with tempfile.TemporaryDirectory() as tmp:
        spec=freeze(SYNTHETIC_MINT)
        async with serve(ws_handler,'127.0.0.1',0) as server:
            ws_port=server.sockets[0].getsockname()[1]
            # No credentials or external endpoints are inherited.
            env=dict(PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ.get('PATH',''),HOME=tmp,
                     LANG='C.UTF-8',PYTHONUTF8='1',PIP_NO_INDEX='1',NO_PROXY='127.0.0.1',
                     SOLANA_WS=f'ws://127.0.0.1:{ws_port}', SOLANA_HTTP=f'http://127.0.0.1:{ws_port}',
                     CENTED_SESSION_DIR=tmp)
            proc=await asyncio.create_subprocess_exec('bash','run.sh','--live','--paper','--mint',SYNTHETIC_MINT,
                '--paper-profile','20','--paper-capital','20','--max-hold','60','--no-browser','--port','0',
                cwd=ROOT,env=env,stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
            try:
                async with asyncio.timeout(16):
                    while True:
                        raw=await proc.stdout.readline()
                        if not raw: raise RuntimeError('paper CLI stopped before serving loopback')
                        line=raw.decode('utf-8','replace').strip()
                        if line.startswith('http://127.0.0.1:'):
                            url=urlsplit(line)
                            if url.hostname!='127.0.0.1' or url.path!='/': raise ValueError('not local desk')
                            port=url.port; break
                    def desk():
                        con=http.client.HTTPConnection('127.0.0.1',port,timeout=1)
                        try:
                            con.request('GET','/live'); resp=con.getresponse()
                            if resp.status!=200: raise RuntimeError('desk /live failed')
                            return json.loads(resp.read())
                        finally: con.close()
                    while True:
                        snap=await asyncio.to_thread(desk)
                        if (len(sessions)>=2 and snap.get('status')=='На связи'
                                and snap.get('focus')==SYNTHETIC_MINT): break
                        await asyncio.sleep(.2)
            finally:
                if proc.returncode is None:
                    proc.terminate()
                    try: await asyncio.wait_for(proc.wait(),3)
                    except TimeoutError:
                        proc.kill(); await proc.wait()
            files=list(Path(tmp).glob('*.jsonl'))
            if len(files)!=1: raise RuntimeError('expected exactly one single-mint journal')
            with files[0].open(encoding='utf-8') as fp:
                result=audit(spec,fp)
            if result['observed_reconnect_runs']<1 or result['ledger']['free_cash_usd']!=20:
                raise RuntimeError('fixture did not demonstrate disconnect and intact cash')
            if result['curve_rows']!=0 or result['ledger']['signals']!=0:
                raise RuntimeError('fixture produced a phantom observation or signal')
            return dict(source='synthetic_loopback_no_market_events',subscribed_connections=len(sessions),
                        observed_rpc_methods=sorted(set(sessions)),report=result)


if __name__=='__main__':
    print(json.dumps(asyncio.run(smoke()),ensure_ascii=False,indent=2,allow_nan=False))
