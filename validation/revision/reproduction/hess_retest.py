import numpy as np,pandas as pd,time
from pathlib import Path
from watermark_pipeline.baselines.methods.hess_nha2023 import HessNha2023Hessenberg
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.benchmark.proposal import balanced
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
m=HessNha2023Hessenberg();rows=[]
for h in ['pepper','Girl','baboon']:
 x=host_image(Path('data/host')/(h+'.bmp'));y,k=m.embed(x,balanced(42))
 for c in [None]+[c for c in normal60() if c.id in {'N02','N14','N33','N40','N44'}]:
  a=y if c is None else apply_normal(y,c,42);t=time.perf_counter();o=m._extract_reference(a,k);old=1000*(time.perf_counter()-t);t=time.perf_counter();n=m.extract(a,k);new=1000*(time.perf_counter()-t);rows.append(dict(host=h,case='clean' if c is None else c.id,disagreements=np.count_nonzero(o!=n),reference_ms=old,new_ms=new));pd.DataFrame(rows).to_csv('/tmp/hess_retest.csv',index=False)
 print(h,flush=True)
