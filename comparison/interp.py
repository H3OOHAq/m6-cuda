"""Direct degree-7 interpolation at eight first-kind Chebyshev nodes per segment.
No inverse ODE, coefficient series, or remainder reduction. Reuse only the
high-precision scalar quantile evaluator and the common probability grid.
"""
from make import D,inv
from pathlib import Path
import struct,hashlib
# positive cos((2i+1)*pi/16)/2 by half-angle identities
r=D(2).sqrt()
nodes=[]
for a in (1,-1):
    for b in (1,-1):
        x=(2+a*(2+b*r).sqrt()).sqrt()/4
        nodes.extend([x,-x])
def basis(i):
    # Monomial form of the ith Lagrange cardinal polynomial
    a=[D(1)]
    for k,x in enumerate(nodes):
        if i==k:continue
        a=[(v-x*w)/(nodes[i]-x) for v,w in zip([0]+a,a+[0])]
    return a
cols=[basis(i) for i in range(8)]
with open('h6.dat','wb') as f:
    for e in range(64):
        h=D(2)**(-8-e)
        for b in range(64):
            p=(64+b+D('.5'))*h
            z=[inv(p+h*x) for x in nodes]
            c=[sum(y*a for y,a in zip(z,row)) for row in zip(*cols)]
            f.write(struct.pack('<8d',*c))
a,b=[Path(p).read_bytes() for p in ('q6.dat','h6.dat')]
for k in range(8):
    x,y=[list(struct.iter_unpack('<8d',v)) for v in (a,b)]
    print(k,sum(p[k]!=q[k] for p,q in zip(x,y)))
print('identical tables:',a==b,'direct hash:',hashlib.sha256(b).hexdigest())
