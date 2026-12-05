import numpy as np, pandas as pd, time,cv2
from PIL import Image
from pathlib import Path
from watermark_pipeline.benchmark.proposal import Profile,Proposal,balanced,parity
from watermark_pipeline.benchmark.attacks import normalize,normal60,apply_normal
from watermark_pipeline.shared.metrics import nc,ber
p=Profile.load('validation/revision/reference_profile.json');m=Proposal(p)
# Fixed public grid, no true attack parameters or payload to scoring.
# Use crop of observed black border as a gate only, not an attack label.
def align(x):
 x=normalize(x); z=m.observe(x); score=lambda z:np.mean(np.cos(2*np.pi*z/p.delta)); baseline=score(z);best=baseline; chosen=z; label='identity'
 # Skip most non-geometric frames. Boundary-connected zero runs provide a
 # candidate gate for black-filled geometric operations, not universal geometry.
 mask=np.all(x==0,axis=2).astype(np.uint8); edge=np.concatenate((mask[0],mask[-1],mask[:,0],mask[:,-1]));
 if np.mean(edge)<.015:return m.decode_coordinates(z),label,baseline,baseline
 for deg in np.arange(-3.5,3.51,.5):
  if deg==0:continue
  A=cv2.getRotationMatrix2D((255.5,255.5),float(deg),1.)
  y=cv2.warpAffine(x,A,(512,512),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
  # Fill only regions mapped from black boundary-connected pixels; no host data.
  msk=cv2.warpAffine(mask,A,(512,512),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)
  if np.mean(msk)<.12 and np.any(msk):y=cv2.inpaint(y,msk,3,cv2.INPAINT_TELEA)
  q=m.observe(y);s=score(q)
  if s>best:best=s;chosen=q;label=f'rotate{deg}'
 for shear in [-.035,-.025,-.015,-.005,.005,.015,.025,.035]:
  A=np.array([[1,shear,0],[0,1,0]],np.float32);y=cv2.warpAffine(x,A,(512,512),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
  msk=cv2.warpAffine(mask,A,(512,512),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)
  if np.mean(msk)<.12 and np.any(msk):y=cv2.inpaint(y,msk,3,cv2.INPAINT_TELEA)
  q=m.observe(y);s=score(q)
  if s>best:best=s;chosen=q;label=f'shear{shear}'
 if best-baseline<.025:return m.decode_coordinates(z),'identity',baseline,best
 return m.decode_coordinates(chosen),label,baseline,best
rows=[]
for h in sorted(Path('data/host').glob('*.bmp')):
 if h.stem.lower()=='lenna':continue
 x=normalize(np.array(Image.open(h).convert('RGB')));w=balanced(42);y,_=m.embed(x,w)
 for c in [None]+[c for c in normal60() if c.id in {'N02','N33','N34','N37','N38','N44','N47','N49'}]:
  a=y if c is None else apply_normal(y,c,42);old=m.extract(a);t=time.perf_counter();new,label,b,s=align(a);ms=1000*(time.perf_counter()-t)
  rows.append(dict(host=h.stem,case='clean' if c is None else c.id,family='clean' if c is None else c.family,old_ber=ber(w,old),new_ber=ber(w,new),old_nc=nc(w,old),new_nc=nc(w,new),chosen=label,score_before=b,score_after=s,ms=ms));pd.DataFrame(rows).to_csv('/tmp/align_pilot.csv',index=False)
 print(h.stem,flush=True)
