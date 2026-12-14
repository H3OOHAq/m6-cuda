from pathlib import Path
import zipfile,hashlib
p=Path("nvidia-mathdx-26.06.1-cuda13.zip")
assert hashlib.sha256(p.read_bytes()).hexdigest()=="c691252f1c7dc8bce2f96f4166604efe11eb11735998f492ffcf9bc2835e424f", "Expected the NVIDIA CUDA 13 zip identified in the report"
with zipfile.ZipFile(p) as f:
    for n in f.namelist():
        rel=n.split('/26.06/')[-1]
        if not rel.startswith(('include/curanddx','include/commondx','LICENSE.txt')) or n.endswith('/'):continue
        dst=(Path('vendor')/rel).resolve()
        assert Path('vendor').resolve() in dst.parents
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(f.read(n))
