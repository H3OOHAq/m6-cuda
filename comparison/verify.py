"""Offline verification. No writes to archived inputs."""
import sys, hashlib, csv, subprocess, tempfile, shutil
from pathlib import Path
import numpy as np
if not __debug__:raise ValueError("Run without -O")
root=Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as d:
    d=Path(d)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,name=line.split('  ',1)
        assert (root/name).resolve().is_relative_to(root)
        assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h, name
        dest=d/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(root/name,dest)
    def run(*args,cwd=d):
        subprocess.run([sys.executable,*args],cwd=cwd,stdout=subprocess.DEVNULL,check=True)
    def check(name):
        def read(p):
            with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
        x,y=read(d/name),read(root/name)
        assert len(x)==len(y)
        for r,s in zip(x,y):
            for key,v in r.items():
                if v!=s[key]:assert np.isclose(float(v),float(s[key]),atol=1e-28,rtol=1e-11),[name,key,v,s[key]]
    run('bound.py')
    assert (d/'bounds.csv').read_text()==(root/'bounds.csv').read_text()
    run('summarize.py');run('matched.py');run('errors.py')
    for file in ['results.csv','ablation_results.csv','errors.csv']:check(file)
    for file in ['in64.bin','ref64.bin']:shutil.copyfile(d/file,d/'ablation'/file)
    run('errors.py',cwd=d/'ablation')
    check('ablation/errors.csv')
    if '--tables' in sys.argv:
        run('make.py','5','6')
        run('interp.py')
        for name in ['q5.dat','q6.dat','h6.dat']:
            assert (d/name).read_bytes()==(root/name).read_bytes(),name
        run('reference.py')
        for name in ['in64.bin','ref64.bin']:
            assert (d/name).read_bytes()==(root/name).read_bytes(),name
        run('independent.py')
        run('errors.py','--prepare')
        assert (d/'checks.bin').read_bytes()==(root/'checks.bin').read_bytes()
    print("OK: archive, pointwise errors, paired measurements, bootstrap intervals, mixed tables"+(", table and reference regeneration" if "--tables" in sys.argv else ""))

