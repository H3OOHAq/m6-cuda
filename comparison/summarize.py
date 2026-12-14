import csv, numpy as np
from pathlib import Path
from collections import Counter
rng=np.random.default_rng(8231271)
summary=[]
import sys
phases=('1','0') if '--no-dx' in sys.argv else ('1','0','dx')
for phase in phases:
    name={'1':'Philox','0':'Xoshiro','dx':'cuRANDDx'}[phase]
    for mode,n,reps in [('sum',15,4096),('store',15,1024),('sde',11,20000)]:
        file=(phase+mode if phase=='dx' else mode+phase)+'.csv'
        with open(file,encoding='utf-8-sig') as f: data=list(csv.DictReader(f))
        algos=(['M6','D6','D5','Giles','LuuB3','LuuB5','CUDA'] if phase!='dx' else ['M6','M6_32','LuuB5','icdf','boxmuller'])
        times={k:[] for k in algos}
        for t in range(-1,n):
            rows=[r for r in data if int(r['round'])==t]
            assert sorted(r['method'] for r in rows)==sorted(algos) and len({r['seed'] for r in rows})==1
            assert sorted(int(r['pos']) for r in rows)==list(range(len(algos)))
            obs=[]
            for r in rows:
                assert r['mode']==mode and r['ph']==('1' if phase=='dx' else phase)
                a=r['method']
                assert int(r['reps'])==reps and int(r['count'])==2*49152*reps
                assert abs(float(r['ns'])-float(r['ms'])*1e6/int(r['count']))<1e-9
                if t>=0:times[a].append(float(r['ms']))
                if phase!='dx' or a in ['M6','LuuB5']:
                    obs.append([float(r[q]) for q in ['check1','check2','miss']])
            assert np.all(np.ptp(obs,axis=0)<1e-7), (file,t,np.ptp(obs,axis=0))
        assert len(data)==(n+1)*len(algos)
        boot=rng.integers(n,size=(50000,n))
        times={k:np.array(v) for k,v in times.items()}
        med={k:np.median(v) for k,v in times.items()}
        bm={k:np.median(v[boot],axis=1) for k,v in times.items()}
        for candidate in (['M6','D6'] if phase!='dx' else ['M6','M6_32']):
            for k in algos:
                ratio=med[k]/med[candidate]
                lo,hi=np.quantile(bm[k]/bm[candidate],[.025,.975])
                row=[name,mode,n,k,med[k],med[k]*1e6/(2*49152*reps),candidate,ratio,lo,hi,int(sum(times[candidate]<times[k]))]
                summary.append(row)
                if candidate=='M6' or (k=='icdf' and candidate=='M6_32'):
                    print('%-9s %-5s %-10s %8.3f ms %8.5f ns %s %.3f [%.3f %.3f] %2d'%(name,mode,k,*row[4:]))
for f in ['clocks.csv','dxclocks.csv']:
    if f=='dxclocks.csv' and 'dx' not in phases:continue
    with open(f) as g:
        rows=[r for r in csv.reader(g) if len(r)==4]
        print(f,len(rows),Counter(r[1] for r in rows).most_common(3))
with open("results.csv","w",newline="") as f:
    w=csv.writer(f)
    w.writerow("source mode rounds baseline median_ms ns_per_scalar candidate speedup low95 high95 wins".split())
    w.writerows(summary)

