import numpy as np
from pathlib import Path
import csv
with open('accuracy.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('kind n maxAbs maxAbsInside4 rms errorNearZero extreme reversals zeros'.split())
 for bits,ids in [(64,['D4','D5','M5','M6','G6']),(32,['F4','F5'])]:
    h,l=np.fromfile(f'ref{bits}.bin').reshape(-1,2).T
    for k in ids:
        x,y=np.fromfile(f'{k}.bin',dtype='<f%d'%(bits//8)).reshape(-1,2).T.astype('d')
        assert np.isfinite(x).all() and len(x)==len(h) and np.all(x==-y)
        err=np.abs((x-h)-l)
        row=[k,len(x),err.max(),err[h<4].max(),np.sqrt(np.mean(err**2)),err[-1],x[0],int(sum(np.diff(x)>0)),sum(x==0)]
        print(*row);w.writerow(row)
