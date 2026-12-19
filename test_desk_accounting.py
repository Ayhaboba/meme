"""Exercise the dashboard's shipped accounting JS; Node is optional for normal operation."""
from pathlib import Path
import shutil, subprocess, unittest

class DeskTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'),'optional Node runtime')
    def test_execution_ui(self):
        page=(Path(__file__).parent/'web/desk.html').read_text()
        js=page.split('<script>',1)[1].split('</script>',1)[0]
        subprocess.run(['node','--check'],input=js,text=True,check=True)
        functions=js[js.index('function accountingView'):js.index('function stats(s)')]
        test='''const assert=require('node:assert/strict'),usd=n=>n==null?'—':'$'+n,colour=n=>n<0?'red':'green';
const base={filled:4,missing:1,wins:2,net:-1};
let a=accountingView({...base,execution:{priced_count:3,unknown_count:1,known_pnl:1,stress_writeoff:-2,stress_pnl:-1}});
assert.equal(a.known,1);assert.equal(a.stress,-1);assert.equal(a.writeoff,-2);assert.equal(a.rate,2/3);
a=accountingView(base);assert.equal(a.known,null);assert.equal(a.writeoff,null);assert.equal(a.stress,-1);
assert.equal(accountingView({...base,missing:0}).known,-1);
assert.equal(accountingView({filled:1,missing:1,wins:0,net:-2}).rate,null);
assert.ok(pnlCell({kind:'UNKNOWN',pnl:-2}).includes('стресс: $-2'));assert.equal(pnlCell({kind:'CANCEL',pnl:0}),'—');
assert.ok(!pnlCell({kind:'SELL',pnl:.25}).includes('стресс'));'''
        subprocess.run(['node','-e',functions+'\n'+test],check=True)
        self.assertIn("pnlCell(o)+'</td></tr>'",js)
