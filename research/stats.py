import csv, numpy as np
from pathlib import Path
def read(file):
    with open(file+'.csv',encoding='utf-8-sig') as f:return [r for r in csv.DictReader(f) if int(r['round'])>=0]
with open('summary.csv','w',newline='') as f,open('speedups.csv','w',newline='') as g:
 w=csv.writer(f);w.writerow('test id name ph n median_ns min_ns max_ns median_ms x2 x4 miss'.split())
 s=csv.writer(g);s.writerow('test base candidate speedup lo hi wins'.split())
 for case in ['arithmetic','stores','langevin','extra','fp32','fp32fast','extra_sde','extra_store','zigsum','zigsde','zigstore']:
    if not Path(case+'.csv').exists():continue
    a=read(case);n=11 if case in ['langevin','extra_sde','zigsde'] else 15
    print(case)
    groups=sorted(set(int(r['id']) for r in a))
    data={}
    for k in groups:
        v=sorted([r for r in a if int(r['id'])==k],key=lambda r:int(r['round']))
        assert [int(r['round']) for r in v]==list(range(n))
        t=data[k]=np.array([float(r['ns']) for r in v])
        assert np.all(t>0)
        ms=np.median([float(r['ms']) for r in v])
        obs=[np.mean([float(r[u]) for r in v]) for u in ['x','y','miss']] if case in ['langevin','extra_sde','zigsde'] else []
        row=[case,k,v[0]['name'],v[0].get('ph',int(k>=3)),n,np.median(t),t.min(),t.max(),ms,*obs]
        w.writerow(row+['']*(12-len(row)))
        print(k,v[0]['name'],f'{np.median(t):.6f}',f'{ms:.2f}',*[round(z,6) for z in obs])
    rng=np.random.default_rng(82163)
    ix=rng.integers(n,size=(50000,n))
    boot={k:np.median(t[ix],axis=1) for k,t in data.items()}
    for j in groups:
        for k in groups:
            if k==j:continue
            lo,hi=np.percentile(boot[j]/boot[k],[2.5,97.5])
            row=[case,j,k,np.median(data[j])/np.median(data[k]),lo,hi,int(np.sum(data[j]>data[k]))]
            s.writerow(row)
            if (j,k) in [(0,7),(2,7),(8,11),(9,11),(0,12),(8,13),(0,2),(3,4)]:print(j,k,' '.join('%.3f'%t for t in row[3:6]))
