"""Use remaining full hours once with unchanged rules. Keep exploratory results separate."""
import sys,json
from pathlib import Path
import prepare
from experiments import run,Networks,ROOT
windows=[f'v2_{i:02}' for i in range(4,15) if i not in (4,9,14)]
if __name__=='__main__':
    nets=Networks()
    results={}
    for name in windows:
        prepare.WINDOWS=[name]
        prepare.prepare(Path(sys.argv[1] if len(sys.argv)>1 else 'raw'))
        results[name]=run(name,nets)
        (ROOT/'reports/holdout.json').write_text(json.dumps(results,allow_nan=False))
