import numpy as np, csv, sys
from pathlib import Path
algorithms="M6 D6 H6 H6m".split()
def checkfiles():
    w=np.fromfile("in64.bin",dtype="<u8")
    r=np.fromfile("ref64.bin",dtype="<f8").reshape(-1,2)
    assert len(w)==len(r)
    n=len(w)
    # Every target in a homogeneous warp and in a randomized warp.
    # For B5 also force a central, exponential and extreme neighbor.
    data=np.repeat(w,32)
    perm=np.random.default_rng(18635).permutation(n)
    mixed=np.pad(w[perm],(0,(-n)%256),constant_values=2**62)
    # force adjacent probability near 1e-4 (8 < -log(2u) < 22).
    forced=np.full_like(data,2**51)
    forced[::32]=w
    deep=np.zeros_like(data)
    deep[::32]=w
    data=np.concatenate((data,forced,deep,mixed))
    data=np.pad(data,(0,(-len(data))%256),constant_values=2**62)
    if '--prepare' in sys.argv:
        data.tofile('checks.bin')
        return
    h,l=r.T
    with open("errors.csv","w",newline='') as f:
        c=csv.writer(f)
        c.writerow("method situation n maxAbs rms maxAbsInside4 maxZ nonfinite".split())
        for name in algorithms:
            y=np.fromfile(name+".bin",dtype="<f8")
            assert len(y)==len(data)
            pure=y[:32*n:32]
            for label,out in [('same',pure),('exp',y[32*n:64*n:32]),('extreme',y[64*n:96*n:32]),('shuffled',y[96*n:96*n+n][np.argsort(perm)])]:
                d=np.abs((out-h)-l)
                row=[name,label,n,d.max(),np.sqrt(np.mean(d**2)),d[h<4].max(),out.max(),np.sum(~np.isfinite(out))]
                c.writerow(row)
                if name=='LuuB5' or label=='same': print(name,label,'max %.6g RMS %.6g core %.6g maxZ %.10f bad %d'%tuple(row[3:]))
                assert np.isfinite(out).all() and d.max()<1e-12
                if name!='LuuB5':assert np.array_equal(pure,out)
checkfiles()
