import json,time,numpy as np,pandas as pd
from pathlib import Path
from watermark_pipeline.benchmark.runner import make_baseline
from watermark_pipeline.benchmark.sources import SOURCES
from watermark_pipeline.benchmark.proposal import balanced
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.shared.metrics import ber,nc,psnr
p=json.load(open('validation/revision/reference_profile.json'));rows=[]
for mid in SOURCES:
 m=make_baseline(mid,p['metadata']['baseline_parameters'][mid]);
 for name in ['Girl','pepper','baboon']:
  x=host_image(Path('data/host')/(name+'.bmp'));w=balanced(42);t=time.perf_counter();y,k=m.embed(x,w);em=1000*(time.perf_counter()-t)
  for c in [None]+[c for c in normal60() if c.id in {'N02','N14','N33','N44'}]:
   a=y if c is None else apply_normal(y,c,42);t=time.perf_counter();z=m.extract(a,k);dt=1000*(time.perf_counter()-t);rows.append(dict(method=mid,source=SOURCES[mid][0],host=name,case='clean' if c is None else c.id,psnr=psnr(x,y),ber=ber(w,z),nc=nc(w,z),embed_ms=em,extract_ms=dt,status='complete',native_reproduction=False));pd.DataFrame(rows).to_csv('/tmp/actual_baseline.csv',index=False)
 print(mid,flush=True)
