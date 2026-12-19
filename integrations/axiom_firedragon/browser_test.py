"""Chromium equivalent (not FireDragon): simulated Axiom page and explicit test journal only."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from playwright.sync_api import sync_playwright
from test_bridge import MINT, PAIR, OTHER, fixture


def main():
    directory = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)
        source=fixture(path/'fake.jsonl')
        ext=path/'chromium-extension'
        shutil.copytree(directory/'extension',ext)
        manifest=json.loads((ext/'manifest.json').read_text())
        manifest.pop('browser_specific_settings')
        manifest['background']={'service_worker':'chromium.js'}
        (ext/'manifest.json').write_text(json.dumps(manifest))
        (ext/'chromium.js').write_text("importScripts('common.js','background.js');")
        bridge=subprocess.Popen([sys.executable,'-u',str(directory/'bridge.py'),str(source)],stdout=subprocess.PIPE,text=True)
        try:
            assert bridge.stdout.readline().strip() == 'MINT: '+MINT
            token=bridge.stdout.readline().strip().split()[-1]
            with sync_playwright() as pw:
                context=pw.chromium.launch_persistent_context(str(path/'profile'), headless=True,
                    executable_path=os.getenv('TEST_CHROMIUM'),ignore_default_args=['--disable-extensions'],
                    args=['--no-sandbox','--disable-extensions-except='+str(ext),'--load-extension='+str(ext)])
                try:
                    context.route('https://axiom.trade/**',lambda r:r.fulfill(status=200,content_type='text/html',body='<html><title>Axiom offline fixture</title><body>Offline test</body></html>'))
                    page=context.pages[0]
                    worker=context.service_workers[0] if context.service_workers else context.wait_for_event('serviceworker',timeout=8000)
                    page.goto('https://axiom.trade/t/'+PAIR+'?chain=sol')
                    # The action button is not always available in headless mode. The service worker
                    # exercises the identical browser APIs and IndexedDB handlers the popup uses.
                    def popup(op, **fields):
                        return worker.evaluate("m => fromPopup(m)",dict(op=op,pair=PAIR,**fields))
                    assert popup('context')['pair'] == PAIR
                    assert popup('bind',mint=MINT,token=token,verified=True)['ok']
                    page.wait_for_function("() => Array.from(document.body.children).some(x => x.style.position==='fixed')")
                    page.wait_for_timeout(1750)
                    overlay=worker.evaluate('pair => enqueue(async()=>update(pair,await getBinding(pair)))',PAIR)
                    assert 'сигнал на вход' in overlay['text'], overlay
                    assert popup('manual',side='BUY',mode='demo',price='0.000002',amount='22',note='<script>never run</script>')['ok']
                    rows=popup('export',after=0)['rows']
                    assert [r['type'] for r in rows]==['model_tick','manual'],rows
                    assert rows[1]['note']=='<script>never run</script>'
                    assert popup('unlink')['ok']
                    assert popup('bind',mint=OTHER,token=token,verified=True)['ok']
                    assert popup('context')['manual']==[]
                    assert popup('export',after=0)['rows'][1]['mint']==MINT
                    overlay=worker.evaluate('pair => enqueue(async()=>update(pair,await getBinding(pair)))',PAIR)
                    assert 'не совпал' in overlay['text'],overlay
                    assert popup('unlink')['ok']
                    assert popup('bind',mint=MINT,token=token,verified=True)['ok']
                    worker.evaluate('pair => enqueue(async()=>update(pair,await getBinding(pair)))',PAIR)
                    assert len(popup('export',after=0)['rows'])==2  # same session, no duplicates
                    stale=fixture(path/'stale.jsonl',stale=True,admitted=0)
                    with source.open('a',encoding='utf-8') as stream:
                        stream.write(stale.read_text().splitlines()[1]+'\n')
                    overlay=worker.evaluate('pair => enqueue(async()=>update(pair,await getBinding(pair)))',PAIR)
                    assert 'устарели' in overlay['text'] or 'котировки' in overlay['text'],overlay
                    page.evaluate("two => history.pushState({}, '', '/t/'+two+'?chain=sol')",OTHER)
                    page.wait_for_timeout(500)
                    assert worker.evaluate("m => fromPopup(m)",{'op':'context'})['pair']==OTHER
                    print('Chromium MV3 contract and offline route: real bridge, persistence, deduplication, mint mismatch, stale/empty input, SPA navigation passed')
                finally:context.close()
        finally:bridge.terminate();bridge.wait(timeout=5)


if __name__=='__main__':main()
