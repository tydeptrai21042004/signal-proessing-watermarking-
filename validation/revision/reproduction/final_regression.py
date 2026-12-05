import numpy as np,pandas as pd,time
from pathlib import Path
from watermark_pipeline.benchmark.proposal import Profile,Proposal,balanced,rgb_sse
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.benchmark.optimization import energy_budget
p=Profile.load('validation/revision/reference_profile.json');rows=[]; speed=[]
for h in sorted(Path('data/host').glob('*.bmp')):
 if h.stem.lower()=='lenna':continue
 x=host_image(h);w=balanced(42);m=Proposal(p);y,_=m.embed(x,w);assert rgb_sse(x,y)<=energy_budget(50.2);assert np.array_equal(m.extract(y),w)
 for c in [None]+normal60():
  z=y if c is None else apply_normal(y,c,42);a=m.decode_coordinates(m.observe_exact(z));b=m.extract(z);rows.append(dict(host=h.stem,case='clean' if c is None else c.id,disagreements=np.count_nonzero(a!=b)))
  if c is None or c.id in {'N02','N14','N33','N44'}:
   ts=[];tt=[]
   for _ in range(5):
    t=time.perf_counter();m.decode_coordinates(m.observe_exact(z));ts.append(1000*(time.perf_counter()-t));t=time.perf_counter();m.extract(z);tt.append(1000*(time.perf_counter()-t))
   speed.append(dict(host=h.stem,case='clean' if c is None else c.id,reference_ms=np.median(ts),new_ms=np.median(tt)))
 pd.DataFrame(rows).to_csv('/tmp/final_precision.csv',index=False);pd.DataFrame(speed).to_csv('/tmp/final_speed.csv',index=False);print(h.stem,flush=True)
# actual integrated fallback case, prior stress failure
p.metadata['target_psnr']=54.;m=Proposal(p);x=host_image(Path('data/host/safari.bmp'));w=balanced(42);y,_=m.embed(x,w);assert np.array_equal(m.extract(y),w);assert rgb_sse(x,y)<=energy_budget(54);print('integrated fallback',m.last_audit,flush=True)
