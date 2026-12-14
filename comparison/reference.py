import random,struct
from make import D,inv
import numpy as np
def test(bits,m):
    rng=random.Random(123)
    points=set()
    for e in range(bits):
        left=1<<(bits-1-e)
        for j in range((1<<m)+1):
            b=left+(left*j>>m)
            for d in [-1,0,1]:
                k=(b+d)|1
                if 0<k<1<<bits:points.add(k>>1)
    for i in range(4096):
        points.add(rng.getrandbits(bits-1))
        points.add(rng.getrandbits(bits-1)>>rng.randrange(bits))
    for j in range(1,bits-1):
        points.add((1<<(bits-1))-(1<<j))
    z=sorted(points)
    np.asarray(z,dtype='<u%d'%(bits//8)).tofile(f'in{bits}.bin')
    with open(f'ref{bits}.bin','wb') as f:
        for j in z:
            x=inv(D(2*j+1)/D(2**(bits+1)))
            hi=float(x)
            f.write(struct.pack('<dd',hi,float(x-D(hi))))
    print(bits,len(z),flush=True)
test(64,6)
test(32,5)
