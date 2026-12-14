"""Hitting times include all paths, with a separate output for censored runs."""
import numpy as np,csv
with open('mfpt.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['stream','replicate','paths','censored','restricted_mean','pair_se','z_vs_66.35217'])
    for src in ['XO','PH']:
        runs=np.fromfile('hits'+src+'.bin',dtype='<i4').reshape(3,49152,2)
        assert runs.min()>=0 and runs.max()<=500000
        for j,t in enumerate([*runs,runs.reshape(-1,2)]):
            nr=int(np.count_nonzero(t==0))
            m=np.where(t,t,500000).mean(axis=1)*.002
            mu=m.mean();se=m.std(ddof=1)/len(m)**.5
            row=[src,'all' if j==3 else j,t.size,nr,mu,se,(mu-66.3521744641)/se if not nr else 'NA']
            print(*row);w.writerow(row)
