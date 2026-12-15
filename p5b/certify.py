"""All-segment integer enclosure using the archived coefficient bytes."""
import csv
from fractions import Fraction as F
from generate import ROOT, ROW, magnitude
from bound import S, ch, fmt, poly_error, up


def check():
    table = list(ROW.iter_unpack((ROOT/'m6p5b.dat').read_bytes()))
    assert len(table) == 16384
    worst = None
    for i, (c0, c1, a, h, l, r, f) in enumerate(table):
        e, b = divmod(i, 256)
        coeff = [F(c0, 1<<59), F(c1, 1<<59)] + [F(z, 1<<57) for z in (a*256+r, h, l, f)]
        # Signed high-half products, then the split degree-two contribution.
        s = abs(f)
        for z in (l, h, r):
            s = abs(z) + up(s, 2)
            assert s < 1<<31
        assert abs(a)*(1<<31) < 1<<63
        slope = abs(c1) + abs(a)*512 + 4*up(s, 2)
        top = abs(c0) + up(slope, 2)
        assert max(slope, top) < 1<<63
        poly = F(poly_error(coeff, e, b, 8), S)
        mag, err = abs(coeff[-1]), F(0)
        for j in range(4, -1, -1):
            coord = mag/(1<<32) if j >= 1 and e+9 < 32 else 0
            rounding = F(5 if j == 1 else 1, 1<<(59 if j <= 1 else 57))
            err = err/2 + coord + rounding
            mag = mag/2 + abs(coeff[j])
        final = F(1, 1<<(113-top.bit_length())) if top.bit_length() > 53 else F(0)
        result = (poly+err+final, e, b, poly, err, final)
        if worst is None or result > worst:
            worst = result
        j = ((256+b)<<55) >> (e+1)
        if j:
            assert magnitude(table, j-1) >= magnitude(table, j)
    low = min(magnitude(table, (1<<63)-1-i) for i in range(32768))
    assert low > 0 and worst[0] < F(1, 10**15)
    def out(v):
        return fmt(up(v.numerator*S, v.denominator))
    result = ['B', len(table), out(worst[0]), out(worst[0]*F(ch,S)+F(1,1<<65)),
              *worst[1:3], *map(out, worst[3:]), low, 0]
    with (ROOT/'results/bounds.csv').open() as g:
        assert list(csv.reader(g))[1] == list(map(str, result))
    j = 4621819117588971519
    assert float(magnitude(table, j)) < float(magnitude(table, j+1))
    print('Verified P5B error and CDF bounds', result[2:4], 'and interior reversal at', j)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run Python without -O')
    check()
