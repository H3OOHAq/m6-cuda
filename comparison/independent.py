"""Independently check the high-precision targets with erfc from the host math library."""
import numpy as np,math
for b in [64,32]:
    j=np.fromfile(f'in{b}.bin',dtype='<u%d'%(b//8))
    p=(j.astype('d')+.5)*2.**(-b)
    z=np.fromfile(f'ref{b}.bin').reshape(-1,2)[:,0]
    ptest=np.array([.5*math.erfc(x/math.sqrt(2.)) for x in z])
    assert max(abs(ptest/p-1))<5.e-14
    print(b,len(p),'max relative erfc residual',max(abs(ptest/p-1)))
