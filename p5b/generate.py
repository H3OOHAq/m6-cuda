"""Regenerate the 512 KiB P5B little-endian table using research/make.py."""
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'research'))
from make import D, coeff, inv, reduce

ROW = struct.Struct('<qqiiihh')


def integer(v, t):
    """Exact integer reference including all floor operations in normal()."""
    c0, c1, a, b, c, d, f = v
    x = t >> 32
    u = d + ((x * (b + ((x * (c + ((x*f) >> 32))) >> 32))) >> 32)
    slope = c1 + ((x*a) >> 22) + 4*((x*u) >> 32)
    return c0 + ((t*slope) >> 64)


def magnitude(table, j):
    odd = 2*j + 1
    e = 64 - odd.bit_length()
    norm = odd << e
    idx = 256*e + ((norm >> 55) & 255)
    t = ((norm << 9) % (1 << 64)) - (1 << 63)
    return integer(table[idx], t)


def generate():
    table = bytearray()
    for e in range(64):
        last = None
        dp = D(2)**(-10-e)
        for b in range(256):
            p = dp * (256 + b + D('.5'))
            c = reduce(coeff(p, dp, 14), 6)
            def q(i, bits):
                return round(c[i] * (1 << bits))
            a = q(2, 49)
            row = [q(0, 59), q(1, 59), a, q(3, 57), q(4, 57), q(2, 57)-256*a, q(5, 57)]
            # Anchor the two closest reachable endpoints to rounded boundaries.
            if e < 54:
                span = (1 << 63) - (1 << (e+9))
                if last is None:
                    last = round(inv(p-dp/2) * (1 << 59))
                right = max(1, round(inv(p+dp/2) * (1 << 59)))
                for _ in range(3000):
                    if integer(row, -span) <= last and integer(row, span) >= right:
                        break
                    row[1] += 1
                else:
                    raise ArithmeticError((e, b))
                last = right
            table.extend(ROW.pack(*row))
    return table


if __name__ == '__main__':
    regenerated = generate()
    if regenerated != (ROOT/'m6p5b.dat').read_bytes():
        raise ValueError('Table differs from the archived coefficients')
    print('Rebuilt and matched', len(regenerated), 'bytes')
