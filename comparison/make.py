"""Generate Gaussian quantile polynomials from the inverse ODE using decimal arithmetic."""
from decimal import Decimal as D, getcontext
from statistics import NormalDist
import math,struct,sys
from pathlib import Path
getcontext().prec=70
SQ=(2*D('3.141592653589793238462643383279502884197169399375105820974944592307816406286')).sqrt()
def sf(x):
    z=-(x*x)/2
    term=x
    c=x
    for n in range(1,400):
        term=term*z/n
        w=term/(2*n+1)
        c+=w
        if abs(w)<D('1e-61'):break
    return D('0.5')-c/SQ
def inv(p):
    x=D(-NormalDist().inv_cdf(float(p)))
    for _ in range(2):
        x+=(sf(x)-p)*SQ*(x*x/2).exp()
    return x
def coeff(p,dp,N=20):
    # z(t) = ISF(p + dp*t); z''= z (z')^2. Track coefficients of z*z'.
    x=inv(p)
    a=[x,-dp*SQ*(x*x/2).exp()]
    b=[]
    for j in range(N-1):
        b.append(sum(a[i]*a[j+1-i]*(j+1-i) for i in range(j+1)))
        a.append(sum(b[i]*a[j+1-i]*(j+1-i) for i in range(j+1))/((j+1)*(j+2)))
    return a
def reduce(a,n):
    # Remainder modulo T_n(2t), interpolating at the n Chebyshev roots.
    c,d=[1],[0,2]
    for i in range(1,n):
        c,d=d,[u-v for u,v in zip([0]+[4*k for k in d],c+[0,0])]
    a=a[:]
    while len(a)>n:
        q=a.pop()/d[-1]
        for j in range(n):
            a[j-n]-=q*d[j]
    return a
def make(m):
    M=1<<m
    with open('q%d.dat'%m,'wb') as f:
        for e in range(64):
            dp=D(2)**(-2-e-m)
            for b in range(M):
                p=dp*(M+b+D('.5'))
                a=coeff(p,dp)
                f.write(struct.pack('<8d',*reduce(a,8)))
    print('generated',m,flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):make(m)
