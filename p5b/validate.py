import numpy as np
from pathlib import Path
import csv
import subprocess
import tempfile
from generate import ROOT, ROW, magnitude

def words():
    mask=(1<<63)-1
    base=np.fromfile(ROOT.parent/'research/in64.bin','<u8')
    s=set(range(4096))|set(range(mask-65535,mask+1))
    for e in range(64):
        for b in range(257):
            v=(((256+b)<<55)>>e)>>1
            for x in range(v-2,v+3):
                if 0<=x<=mask:s.add(x)
    random=np.random.default_rng(31337).integers(0,1<<63,131072,dtype=np.uint64)
    x=np.concatenate([base,np.array(sorted(s),dtype=np.uint64),random])
    return np.concatenate([x,x|(1<<63)])


def check(folder, w):
    table = list(ROW.iter_unpack((ROOT/'m6p5b.dat').read_bytes()))
    z = np.fromfile(folder/'points.bin', '<f8').reshape(len(w), 2)
    n = len(w)//2
    expected = np.fromiter((float(magnitude(table, int(j)))*2**-59 for j in w[:n]),
                           dtype='<f8', count=n)
    both = np.concatenate([expected, -expected])
    assert np.isfinite(z).all() and (z[:n] > 0).all()
    for col in z.T:
        assert np.array_equal(col.view('<u8'), both.view('<u8'))
    h, l = np.fromfile(ROOT.parent/'research/ref64.bin', '<f8').reshape(-1, 2).T
    err = np.abs((z[:len(h), 0] - h) - l)
    with (ROOT/'results/points.csv').open() as f:
        record = next(r for r in csv.DictReader(f) if r['method'] == 'P5B')
    assert len(w) == int(record['stress_words']) and len(h) == int(record['ref_points'])
    assert err.max() == float(record['max_abs'])
    print('Both CUDA encodings match the integer reference on', len(w), 'words')
    print('Largest absolute error on', len(h), 'hi/lo reference points', err.max())
    dtype = np.dtype([('x', '<f8', 2), ('hit', '<i4', 2)])
    def paths(k):
        return np.concatenate([np.fromfile(folder/f'{k}-{b}.bin', dtype) for b in range(3)])
    ref = paths('M6I')
    with (ROOT/'results/paths.csv').open() as f:
        for r in csv.DictReader(f):
            k = r['method']
            a = paths(k)
            assert np.isfinite(a['x']).all() and a['hit'].size == int(r['n'])
            assert a.tobytes() == paths('fast-'+k).tobytes()
            assert (a['hit'] == 0).sum() == int(r['censored'])
            assert np.array_equal(a['hit'], ref['hit'])
            print(k, 'validated', a['hit'].size, 'paths, largest terminal difference',
                  np.abs(a['x'] - ref['x']).max())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        w = words()
        w.tofile(folder/'words.bin')
        for flag in ('-DBASE', '-DFAST_HIT'):
            exe = folder/(flag[2:]+'.exe')
            subprocess.run(['nvcc', '-std=c++17', '-O3', '-arch=sm_89', flag,
                            'check.cu', '-o', exe], cwd=ROOT, check=True)
            subprocess.run([exe, folder], cwd=ROOT, check=True)
        check(folder, w)
