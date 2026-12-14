"""Build the matched-grid ablation in a subdirectory. Preserves original timing files."""
from pathlib import Path
import shutil
d=Path('ablation');d.mkdir(exist_ok=True)
for fn in ['q5.dat','q6.dat','h6.dat','common.h','dq.cuh','table.cuh','checks.bin','ref64.bin','in64.bin','approx.cuh']:
    shutil.copyfile(fn,d/fn)
s=Path('compare.cu').read_text()
s=s.replace('enum Alg {M6,D6,D5,GILES,LUU3,LUU5,CUDAN,NUM};','#include "table.cuh"\nenum Alg {M6,D6,H6,H6m,NUM};')
s=s.replace('"M6","D6","D5","Giles","LuuB3","LuuB5","CUDA"','"M6","D6","H6","H6m"')
s=s[:s.index('    if constexpr(K==D5)')]+'''    if constexpr(K==H6)return lookup_fp<false>(w,ptr);
    return lookup_fp<true>(w,ptr);
'''+s[s.index('}\n__global__ void init'):]
s=s.replace('F(M6),F(D6),F(D5),F(GILES),F(LUU3),F(LUU5),F(CUDAN)','F(M6),F(D6),F(H6),F(H6m)')
s=s.replace('    const void* tables[NUM]={copy(mix),copy(full),copy(small)};', '''    auto direct=read<Raw>("h6.dat");
    if(direct.size()!=4096)return 1;
    std::vector<Mixed> m;
    for(auto& z:direct)m.push_back({z.a,z.b,make_float4(float(z.c.x),float(z.c.y),float(z.d.x),float(z.d.y))});
    const void* tables[NUM]={copy(mix),copy(full),copy(direct),copy(m)};''')
s=s.replace('258700','759566').replace('8210971','4519351')
(d/'ablation.cu').write_text(s)
(d/'errors.py').write_text(Path('errors.py').read_text().replace('M6 D6 D5 Giles LuuB3 LuuB5 CUDA','M6 D6 H6 H6m'))
(d/'time.ps1').write_text(Path('time.ps1').read_text().replace('compare.exe','ablation.exe').replace('0 1 2 3 4 5 6','0 1 2 3').replace('15 0 4096','21 0 8192').replace('15 1 1024','21 1 1024').replace('11 2 20000','15 2 20000'))
