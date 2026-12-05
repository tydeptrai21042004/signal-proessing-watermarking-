import numpy as np, pandas as pd, time
from PIL import Image
from pathlib import Path
from watermark_pipeline.benchmark.proposal import Profile,Proposal,balanced,spectrum,rgb_sse
from watermark_pipeline.benchmark.direct_repair import repair
from watermark_pipeline.benchmark.optimization import energy_budget
from watermark_pipeline.benchmark.attacks import normalize,normal60,apply_normal
from watermark_pipeline.shared.metrics import nc,ber,psnr
p=Profile.load('validation/revision/reference_profile.json'); rows=[]
for db in (50.2,52,54):
 for h in sorted(Path('data/host').glob('*.bmp')):
  if h.stem.lower()=='lenna':continue
  x=normalize(np.array(Image.open(h).convert('RGB')));w=balanced(42);bits=(w.ravel()>0).astype(np.uint8)
  p.metadata['target_psnr']=db;p.metadata['direct_repair']=False;m=Proposal(p); start=time.perf_counter()
  try:y,t,c,e=m._embed(x,w); old=True
  except Exception as exc:y=None;old=False
  oldms=(time.perf_counter()-start)*1000
  start=time.perf_counter(); r=repair(m,x,spectrum(x),bits,energy_budget(db)); newms=(time.perf_counter()-start)*1000
  row=dict(host=h.stem,db=db,old_success=old,direct_success=r is not None,old_ms=oldms,direct_ms=newms)
  for tag,im in [('old',y),('direct',r[0] if r else None)]:
   if im is not None:
    vals=[]
    for c in normal60():
     if c.id in {'N02','N14','N23','N32','N38','N44','N59'}:
      pred=m.extract(apply_normal(im,c,42));vals.append((ber(w,pred),nc(w,pred)))
    row.update({tag+'_psnr':psnr(x,im),tag+'_clean':ber(w,m.extract(im)),tag+'_ber':np.mean(np.array(vals)[:,0]),tag+'_nc':np.mean(np.array(vals)[:,1])})
  rows.append(row);pd.DataFrame(rows).to_csv('/tmp/fixpssp_pilot.csv',index=False);print(row,flush=True)
