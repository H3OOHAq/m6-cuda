"""Integer enclosure for every M6 and D5 input, directly from the table bytes.
See BOUND.md for the proof and hardware assumptions. Run with standard Python.
"""
import csv
import math
import struct
from pathlib import Path

S = 10**90                 # directed decimal fixed-point scale
D = 1 << 192                # exact denominator of each rescaled coefficient
N = 300

def up(a, b):
    """ceil(a/b), b>0."""
    return -((-a)//b)

def mach_atan(n):
    # Alternating series for arctan(1/n), enclose the omitted terms.
    lo = hi = 0
    power = n
    k = 0
    while True:
        den = (2*k+1)*power
        if den > S:
            return lo-1, hi+1
        a = S if k % 2 == 0 else -S
        lo += a//den
        hi += up(a,den)
        k += 1
        power *= n*n

al, ah = mach_atan(5)
bl, bh = mach_atan(239)
pi_l, pi_h = 16*al-4*bh, 16*ah-4*bl
cl = math.isqrt(S**3//(2*pi_h))
ch = math.isqrt(S**3//(2*pi_l))+1
assert 0 < cl < ch < S

def center(c):
    """Enclose phi(c) and Q(c), c a positive binary64 value."""
    x, y = c.as_integer_ratio()
    a, b = x*x, 2*y*y
    assert 0 < a < 43*b
    tl = th = S
    el = eh = il = ih = 0
    for k in range(N+1):
        l, h = (tl, th) if k%2 == 0 else (-th, -tl)
        el += l
        eh += h
        il += l//(2*k+1)
        ih += up(h,2*k+1)
        den = b*(k+1)
        tl = tl*a//den
        th = up(th*a,den)
    # Since a/b < 43, both alternating series decrease in magnitude
    # beyond N. The first omitted exponential term bounds both tails.
    assert 0 < el-th and 0 < il-th
    pl = (el-th)*cl//S
    ph = up((eh+th)*ch,S)
    ql = S//2 - up((ih+th)*ch*x,S*y)
    qh = S//2 - (il-th)*cl*x//(S*y)
    assert 0 < pl <= ph and 0 < ql <= qh
    return pl, ph, ql, qh

def exact_scaled(x, shift):
    n,d = x.as_integer_ratio()
    den = d<<shift
    assert (D*n)%den == 0
    return (D*n)//den

def convolution(a,b):
    r = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            r[i+j] += x*y
    return r

def poly_error(c, e, b, m):
    # v = 2t, P(v) = sum(c[i] * 2**(-i) * v**i)
    a = [exact_scaled(x,i) for i,x in enumerate(c)]
    rad = sum(map(abs,a[1:])) + up(D,10**10)
    assert 32*(2*abs(a[0])*rad+rad*rad) < 2*D*D
    deriv = [(i+1)*x for i,x in enumerate(a[1:])]
    res = convolution(a,convolution(deriv,deriv))  # D^3 (P P'^2 - P'')
    for i,x in enumerate(deriv[1:]):
        res[i] -= (i+1)*x*D**2
    r = sum(up(abs(x)*S,D**3*(i+1)*(i+2)) for i,x in enumerate(res))
    pl, ph, ql, qh = center(c[0])
    # p = (2*(2^m + b)+1)/den;  h/2 = 1/den
    den = 1 << (e+3+m)
    pnum = 2*((1<<m)+b)+1
    e0 = up(max(abs(q*den-S*pnum) for q in (ql,qh)),den)
    e1 = up(max(abs(p*a[1]*den+S*D) for p in (pl,ph)),D*den)
    low, high = 31*pl//32, up(32*ph,31)
    error = up(S*(e0+e1)+high*r,low)
    assert 0 < low and error*10**10 < S
    return error

def fp_error(c, mixed):
    # Bound the error of the actual Horner recurrence relative to exact
    # coefficients at the untruncated t. Every quantity is rounded upward.
    b = up(abs(exact_scaled(c[7],0))*S,D)
    error = 0
    for i in range(6,-1,-1):
        single = mixed and i>=4
        prec, emin = (24,126) if single else (53,1022)
        old = b
        b = up(b,2)+up(abs(exact_scaled(c[i],0))*S,D)
        error = up(error,2)+up(old,1<<52)
        if single:
            error += up(old,1<<25)
        error += up(b+error,1<<prec) + up(S,1<<emin)
    return error

def binary32(a):
    return struct.unpack('<f',struct.pack('<f',a))[0]

def fmt(n):
    # Conservative output with 20 decimal places.
    return '0.'+str(up(n*10**20,S)).zfill(20)

def check(name,m,mixed):
    raw = Path(f'q{m}.dat').read_bytes()
    assert len(raw) == (64<<m)*64
    poly = fp = total = 0
    worst = -1
    for k, row in enumerate(struct.iter_unpack('<8d',raw)):
        e,b = divmod(k,1<<m)
        c = row[:4]+tuple(map(binary32,row[4:])) if mixed else row
        a = poly_error(c,e,b,m)
        f = fp_error(c,mixed)
        poly = max(poly,a)
        fp = max(fp,f)
        if a+f > total:
            total = a+f
            worst = k
    cdf = up(S,1<<65)+up(total*ch,S)
    return [name,64<<m,*map(fmt,[poly,fp,total,cdf]),*divmod(worst,1<<m)]

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Use python without -O so all enclosure checks run.')
    rows = [check('M6',6,True),check('D5',5,False)]
    with open('bounds.csv','w',newline='') as f:
        w = csv.writer(f)
        w.writerow('name rows polynomial arithmetic combined cdf worst_bound_layer worst_bound_bin'.split())
        for row in rows:
            print(*row)
            w.writerow(row)
