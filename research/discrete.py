import numpy as np
# Backward equation for the discrete Euler chain, Gaussian transition density.
# Gauss-Legendre panels integrate the pre-hit continuation on [-3,1].
for panels in (60,80,100):
    z,w=np.polynomial.legendre.leggauss(12)
    x=(-3+(2*np.arange(panels)[:,None]+1+z)*2/panels).ravel()
    weights=np.tile(w*2/panels,panels)
    def transition(a):
        mu=a+.002*a*(1-a*a)
        return np.exp(-.5*((x-mu)/.02)**2)*weights/(.02*np.sqrt(2*np.pi))
    Q=transition(x[:,None])
    m=np.linalg.solve(np.eye(len(x))-Q,np.full(len(x),.002))
    print(panels,.002+transition(-1.)@m)
    if panels==60:
        # m - Q^N m is the restricted mean on the grid.
        v=m.copy()
        power=49999
        while power:
            if power&1: v=Q@v
            power//=2
            if power: Q=Q@Q
        print("RMST100",.002+transition(-1.)@(m-v))
