from make import *
for m in [4,5]:
    with open('f%d.dat'%m,'wb') as f:
        for e in range(32):
            dp=D(2)**(-2-e-m)
            for b in range(1<<m):
                p=dp*((1<<m)+b+D('.5'))
                f.write(struct.pack('<4f',*reduce(coeff(p,dp),4)))
