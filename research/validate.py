import numpy as np,math,csv,hashlib
with open('validation.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('id pairs mean variance skew excess rho rho22 pXY chi7 p7 radialKS radialKSscaled lagThread lagNeighbor abs3 abs4 abs5 abs6 max p_x_positive p_x_ge_y maxCDFgrid sha256'.split())
 for i in [5,7,12,10,11,13]:
    v=np.memmap(f'pairs{i}.bin',dtype='<f8',mode='r').reshape(128,49152,2)
    assert np.isfinite(v).all()
    x,y=v.reshape(-1,2).T
    n=len(x)
    rho=np.corrcoef(x,y)[0,1]
    rho22=np.corrcoef(x*x,y*y)[0,1]
    p=np.mean(abs(x)>=abs(y))
    bins=np.bincount((np.floor(np.arctan2(y,x)*4/math.pi).astype(int)%8),minlength=8)
    chi=np.sum((bins-n/8)**2)/(n/8);t=chi/2
    p7=math.erfc(math.sqrt(t))+sum(math.exp(-t)*t**a/math.gamma(a+1) for a in [.5,1.5,2.5])
    u=np.sort(-np.expm1(-.5*(x*x+y*y)))
    d=u-np.arange(n)/n
    ks=max(d.max(),1/n-d.min())
    mu=v.mean();var=v.var()
    z=(v-mu)/np.sqrt(var); z2=z*z
    skew=(z*z2).mean();ex=(z2*z2).mean()-3
    lag=(z[1:]*z[:-1]).mean()
    near=(z[:,1:]*z[:,:-1]).mean()
    ab=abs(v)
    tail=[np.count_nonzero(ab>=r) for r in (3,4,5,6)]
    cut=np.linspace(-6,6,1201)
    c=np.bincount(np.clip(np.floor((v.ravel()+6)*100).astype(int)+1,0,1201),minlength=1202).cumsum()[:-1]/v.size
    diff=np.max(abs(c-np.fromiter((math.erfc(-q/math.sqrt(2))/2 for q in cut),float)))
    row=[i,n,mu,var,skew,ex,rho,rho22,p,chi,p7,ks,ks*np.sqrt(n),lag,near,*tail,ab.max(),np.mean(x>0),np.mean(x>=y),diff,hashlib.sha256(v).hexdigest()]
    w.writerow(row);f.flush()
    print(i,*(f'{float(t):.5g}' for t in row[2:-1]),flush=True)
    del z,z2,ab,u,d
