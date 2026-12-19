"""Rebuild the USD100 model independently of the baseline cache and weights."""
import os,sys,shutil,tempfile,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'
def main():
    if not (root/'data/july.csv.gz').is_file():
        subprocess.run([sys.executable,'bootstrap.py'],cwd=root,check=True)
    target=root/'usd100'
    target.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as work:
        d=Path(work)
        for src in root.glob('*.py'):shutil.copy(src,d)
        (d/'data').symlink_to(root/'data',target_is_directory=True)
        src=d/'oracle.py'
        text=src.read_text()
        assert 'Q=[.5,.75,1.]' in text
        src.write_text(text.replace('Q=[.5,.75,1.]','Q=[2.5,3.75,5.]'))
        for command in [['oracle.py','july'],['model.py'],['decisions.py']]:
            subprocess.run([sys.executable,*command],cwd=d,check=True)
        for name in ('multi','entry','exit'):
            file=d/(name+'.npz')
            file.replace(target/file.name)
if __name__=='__main__':main()
