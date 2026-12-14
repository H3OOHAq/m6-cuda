import hashlib
from pathlib import Path
import numpy as np
import csv
a,b=[np.fromfile(p,dtype='<f8').reshape(-1,8) for p in ['q6.dat','h6.dat']]
def pack(x):
    return b''.join(r[:4].tobytes()+r[4:].astype('<f4').tobytes() for r in x)
assert a.shape==b.shape==(4096,8) and pack(a)==pack(b)
assert (a!=b).sum(axis=0).tolist()==[0]*7+[41]
print('Different entries by order:',(a!=b).sum(axis=0))
print('Table after conversion',len(pack(a)),hashlib.sha256(pack(a)).hexdigest())
rng=np.random.default_rng(175631)
out=[]
for ph,name in [(1,"Philox"),(0,"Xoshiro")]:
    for mode,n,reps in [('sum',21,8192),('store',21,1024),('sde',15,20000)]:
        file=Path("ablation")/(mode+str(ph)+'.csv')
        with file.open(encoding='utf-8-sig') as f:data=list(csv.DictReader(f))
        algos=['M6','D6','H6','H6m']
        times={k:[] for k in algos}
        assert len(data)==(n+1)*4
        for t in range(-1,n):
            rows=[r for r in data if int(r['round'])==t]
            assert sorted(r['method'] for r in rows)==sorted(algos) and len({r['seed'] for r in rows})==1
            assert sorted(int(r['pos']) for r in rows)==list(range(len(algos)))
            obs=[]
            for r in rows:
                assert r['mode']==mode and int(r['ph'])==ph
                a=r['method']
                assert int(r['reps'])==reps and int(r['count'])==2*49152*reps
                assert abs(float(r['ns'])-float(r['ms'])*1e6/int(r['count']))<1e-9
                if t>=0:times[a].append(float(r['ms']))
                obs.append([float(r[q]) for q in ['check1','check2','miss']])
            assert np.all(np.ptp(obs,axis=0)<1e-7), (file,t,np.ptp(obs,axis=0))
        ix=rng.integers(n,size=(50000,n))
        times={k:np.array(v) for k,v in times.items()}
        med={k:np.median(v) for k,v in times.items()}
        bm={k:np.median(v[ix],axis=1) for k,v in times.items()}
        for candidate in ['M6','D6','H6m']:
            for k in algos:
                ratio=med[k]/med[candidate]
                lo,hi=np.quantile(bm[k]/bm[candidate],[.025,.975])
                row=[name,mode,n,k,med[k],med[k]*1e6/(2*49152*reps),candidate,ratio,lo,hi,int(sum(times[candidate]<times[k]))]
                out.append(row)
                if candidate=='M6':print('%-9s %-5s %-4s %8.3f ms %8.5f ns %s %.3f [%.3f %.3f] %2d'%(name,mode,k,*row[4:]))
with open("ablation_results.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("source mode rounds baseline median_ms ns_per_scalar candidate speedup low95 high95 wins".split())
    w.writerows(out)
