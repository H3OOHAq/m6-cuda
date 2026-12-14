from pathlib import Path
import hashlib,csv,numpy as np,sys,shutil,tempfile,subprocess,os
root=Path(__file__).resolve().parent
def rows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
if (root/'SHA256SUMS').exists():
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,n=line.split('  ',1)
        if digest(root/n)!=h:raise ValueError(n)
for name,n,keys in [('arithmetic',15,10),('stores',15,10),('langevin',11,8),('extra',15,8),('zigsum',15,5),('zigstore',15,5),('zigsde',11,5),('fp32',15,5),('fp32fast',15,5)]:
    a=rows(root/(name+'.csv'))
    assert len(a)==(n+1)*keys
    for t in range(-1,n):
        b=[r for r in a if int(r['round'])==t]
        assert len(b)==keys==len({r['id'] for r in b})
        for r in b:
            count=int(r.get('count',49152*200000))
            assert abs(float(r['ms'])*1e6/count-float(r['ns']))<1e-8
            if 'reps' in r:
                target=2*49152*int(r['reps'])
                if r['mode']=='0' and r['name']=='ZG8':
                    assert abs(count/target-.94805945)<.0002
                else:assert count==target
with tempfile.TemporaryDirectory() as temp:
    p=Path(temp)
    for path in root.iterdir():
        if path.suffix in ('.py','.csv','.bin','.dat') and not path.name.startswith('pairs'):shutil.copy2(path,p)
    def run(*args):
        subprocess.run([sys.executable,*args],cwd=p,check=True,stdout=subprocess.DEVNULL)
    for name in ['stats.py','accuracy.py','mfpt.py','independent.py','bound.py']:run(name)
    assert (p/'bounds.csv').read_text()==(root/'bounds.csv').read_text()
    inp=np.fromfile(root/'in64.bin',dtype='<u8')
    out=np.fromfile(root/'M6.bin',dtype='<f8').reshape(-1,2)[:,0]
    mask=np.diff(out)>0
    assert mask.sum()==109 and np.all(np.diff(inp)[mask]==1)
    assert np.max(np.diff(out)[mask]/np.spacing(out[:-1][mask]))==1
    for item in rows(p/'bounds.csv'):
        observed=next(r for r in rows(p/'accuracy.csv') if r['kind']==item['name'])
        assert float(observed['maxAbs']) <= float(item['combined'])
    for name in ['summary','speedups','accuracy','mfpt']:
        a=rows(p/(name+'.csv'));b=rows(root/(name+'.csv'))
        assert len(a)==len(b)
        for r,s in zip(a,b):
            for k,v in r.items():
                if v!=s[k]: assert np.isclose(float(v),float(s[k]),rtol=1e-10,atol=1e-25)
    if '--tables' in sys.argv:
        run('make.py','4','5','6');run('make32.py')
        for f in root.glob('*.dat'):assert digest(p/f.name)==digest(f)
for r in rows(root/'validation.csv'):
    b=root/('pairs'+r['id']+'.bin')
    if b.exists():assert digest(b)==r['sha256']
print('OK: archived measurements, sample counts, accuracy, error enclosures, timing intervals and first-passage estimates.')
