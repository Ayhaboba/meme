"""Read-only local server for the dynamic policy."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import argparse,asyncio,gzip,threading,webbrowser,json
import feed
from controls import configure
from oracle import ROOT
from mamba_view import archive_volatility
from launch_risk import archive_risk

def main():
    parser=argparse.ArgumentParser()
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--live',action='store_true')
    modes.add_argument('--preview-models',action='store_true',help='Локальная проверка UI на реальных весах и синтетических ценах, без RPC.')
    parser.add_argument('--paper',action='store_true',help='Compatibility flag. All modes are paper only.')
    parser.add_argument('--mint',nargs='?',const='')
    parser.add_argument('--record',action='store_true')
    parser.add_argument('--max-hold',type=int,choices=range(1,601))
    parser.add_argument('--paper-profile',type=int,choices=(20,100))
    parser.add_argument('--paper-capital',type=float,help='Старт выбранного виртуального профиля: $1–$10000.')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--shadow-wait',help='Opt-in one-mint WAIT observer; provide a new .sqlite path.')
    parser.add_argument('--no-browser',action='store_true')
    args=parser.parse_args()
    if args.mint is not None:
        try:
            args.mint=feed.validate_mint(args.mint or input('Mint Solana: '))
        except ValueError as exc:
            parser.error(str(exc)+' Введите адрес токена, например адрес, оканчивающийся на pump.')
    if not args.live and (args.mint or args.record or args.max_hold or args.paper_profile is not None or args.paper_capital is not None):parser.error('Требуется --live')
    configure(dict(hold=args.max_hold or 60))
    monitor=None
    wait_shadow=None
    if args.shadow_wait:
        if not args.live or not args.mint:
            parser.error('--shadow-wait requires --live and an explicit --mint')
        from research.feedback_train.bridge import Bridge
        try:wait_shadow=Bridge(args.mint,args.shadow_wait)
        except ValueError as exc:parser.error(str(exc))
    if args.live:
        monitor=feed.Monitor(args.mint,args.max_hold,wait_shadow=wait_shadow)
        changes={'profile':args.paper_profile or 20}
        if args.paper_capital is not None:changes['capital']=args.paper_capital
        try:monitor.change_settings(changes)
        except ValueError as exc:parser.error(str(exc))
        # Serve current config before the network handshake or first market tick.
        monitor.advance(int(feed.time.time())-1,{})
        threading.Thread(target=asyncio.run,args=(feed.run(args.mint,args.max_hold,args.record,monitor),),daemon=True).start()
    preview=None
    if args.preview_models:
        from model_view import fixture
        monitor=feed.Monitor()
        monitor.advance(int(feed.time.time())-1,{})
        content=json.loads(feed.snapshot)
        content.update(fixture(monitor.agents))
        preview=json.dumps(content,allow_nan=False).encode()
    from research.live_research_models import ResearchModels, load_chart
    research=ResearchModels.load()
    chart=load_chart()
    if chart is None:
        archive_predictions=research.archive_example()
    else:
        summary=chart.pop('feature_summary')
        archive_predictions=research.archive_example(summary,f"{chart['mint']}:{chart['decision']}")
    research_models=json.dumps(dict(archive=archive_predictions,live=research.evaluate(),chart=chart,cryptomamba_ssm=archive_volatility(chart)),
                              ensure_ascii=False,allow_nan=False).encode()
    risk_archive=archive_risk(chart)
    try:
        # Fixed aggregate research report; standard startup does not import ML
        # libraries, deserialize weights or download third-party tapes.
        risk_archive['survival_pilot']=json.loads((ROOT/'research/launch_survival/archive.json').read_text())
    except (OSError,ValueError,TypeError):
        risk_archive['survival_pilot']=None
    launch_risk=json.dumps(risk_archive,ensure_ascii=False,allow_nan=False).encode()
    root=ROOT/'reports'
    examples=gzip.decompress((root/'examples.json.gz').read_bytes())
    summary=(root/'results.json').read_bytes()
    html=(ROOT/'web/desk.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path!='/settings' or not args.live:return self.send_error(404)
            if self.headers.get('Origin')!=f'http://127.0.0.1:{self.server.server_port}' or self.headers.get_content_type()!='application/json':return self.send_error(403)
            try:
                n=int(self.headers.get('Content-Length',0))
                if not 0<n<=2048:raise ValueError()
                payload=json.dumps(monitor.change_settings(json.loads(self.rfile.read(n))),ensure_ascii=False).encode()
                status=200
            except feed.CapitalLocked as exc:
                status=409
                payload=json.dumps({'error':str(exc)},ensure_ascii=False).encode()
            except (ValueError,OverflowError,RecursionError) as exc:
                status=400
                payload=json.dumps({'error':str(exc) or 'Недопустимое значение настройки.'},ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type','application/json; charset=utf-8')
            self.end_headers()
            self.wfile.write(payload)
        def do_GET(self):
            if self.path=='/type.css':content=(ROOT/'web/type.css').read_bytes()
            elif self.path=='/':content=html
            elif self.path=='/examples':content=examples
            elif self.path=='/results':content=summary
            elif self.path=='/research-models':content=research_models
            elif self.path=='/launch-risk':content=launch_risk
            elif self.path=='/live':content=feed.snapshot if args.live else (preview or b'null')
            else:return self.send_error(404)
            self.send_response(200)
            self.send_header('Content-Type',('text/html' if self.path=='/' else 'text/css' if self.path=='/type.css' else 'application/json')+'; charset=utf-8')
            self.send_header('Content-Length',str(len(content)))
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            self.wfile.write(content)
        def log_message(self,*args):pass
    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        url='http://127.0.0.1:%s/'%server.server_port
        print(url,flush=True)
        if not args.no_browser:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
if __name__=='__main__':main()
