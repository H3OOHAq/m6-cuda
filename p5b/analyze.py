"""Recompute the archived runs or summarize a new two-method run."""
import csv
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
KEYS = ['M6I', 'P5B']
TESTS = [
    ('sum', 'base', 0, 4096), ('strict', 'strict', 0, 4096),
    ('store', 'base', 1, 1024), ('sde', 'base', 2, 10000),
    ('sde-fast', 'hit', 2, 10000), ('long', 'base', 2, 50000),
    ('long-fast', 'hit', 2, 50000),
]


def analyze(folder, prefix='', verify=False):
    rng = np.random.default_rng(123045)
    summary, ratios, paths = [], [], {}
    for mode, version, task, steps in TESTS:
        batches, nt = ([91], 9) if steps == 50000 else ([71, 72], 13)
        data, core = [], []
        count = steps * 98304
        for b in batches:
            with (folder/f'{prefix}{version}-{b}.csv').open() as f:
                rows = [r for r in csv.DictReader(f) if int(r['mode']) == task]
            assert len(rows) == 2*(nt+1)
            for i in range(-1, nt):
                d = {r['method']: r for r in rows if int(r['round']) == i}
                assert set(d) == set(KEYS)
                for k, r in d.items():
                    assert int(r['seed']) == 9204325 + 9381*i + 307*task + b*739813
                    assert int(r['count']) == count and float(r['ms']) > 0
                    assert abs(float(r['ms'])-float(r['pre_ms'])-float(r['core_ms'])) < .001
                    if task == 2:
                        key, result = (b, i, k), (r['check'], r['miss'])
                        if version == 'base':
                            paths[key] = result
                        else:
                            assert paths[key] == result
                if i >= 0:
                    data.append([float(d[k]['ms']) for k in KEYS])
                    core.append([float(d[k]['core_ms']) for k in KEYS])
        a = np.array(data)
        med = np.median(a, axis=0)
        indices = np.concatenate([rng.integers(nt, size=(50000, nt))+nt*j
                                  for j in range(len(batches))], axis=1)
        boot = np.median(a[indices], axis=1)
        for j, k in enumerate(KEYS):
            by_batch = np.median(a[:, j].reshape(-1, nt), axis=1)
            summary.append([mode, k, len(a), med[j], count*1e-6/med[j],
                            np.median(core, axis=0)[j], by_batch[0],
                            by_batch[1] if len(by_batch) == 2 else ''])
        lo, hi = np.percentile(boot[:, 0]/boot[:, 1], [2.5, 97.5])
        ratios.append([mode, 'P5B', 'M6I', med[0]/med[1], lo, hi,
                       int((a[:, 0] > a[:, 1]).sum()), len(a)])
        print(f'{prefix}{mode:<10}  M6-I {med[0]:8.3f} ms  P5B {med[1]:8.3f} ms  {med[0]/med[1]:.3f}x')
    tables = [('summary', 'mode method n ms G_per_s core_ms batch1_ms batch2_ms', summary),
              ('ratios', 'mode candidate baseline speedup lo95 hi95 wins n', ratios)]
    for name, header, rows in tables:
        path = folder/f'{prefix}{name}.csv'
        if verify:
            with path.open() as f:
                archived = list(csv.reader(f))
            assert archived[0] == header.split() and len(archived) == len(rows)+1
            for a, b in zip(archived[1:], rows):
                assert len(a) == len(b)
                for s, v in zip(a, b):
                    if isinstance(v, str):
                        assert s == v
                    else:
                        assert np.isclose(float(s), v, atol=1e-13, rtol=1e-13), (path, s, v)
        else:
            with path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header.split())
                writer.writerows(rows)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    if len(sys.argv) == 1:
        for prefix in ('', 'repeat-'):
            analyze(ROOT/'results', prefix, verify=True)
        print('Standalone benchmark')
        analyze(ROOT/'results/standalone', verify=True)
    else:
        folder = Path(sys.argv[1]).resolve()
        if folder.is_relative_to((ROOT/'results').resolve()):
            raise ValueError('Use a separate folder for fresh measurements')
        analyze(folder)
