import numpy as np, pandas as pd,time,cv2
from pathlib import Path
from watermark_pipeline.benchmark.proposal import Profile,Proposal,balanced
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.benchmark.attacks import normalize,normal60,apply_normal
from watermark_pipeline.shared.metrics import ber,nc
p=Profile.load('validation/revision/reference_profile.json');m=Proposal(p)
def estimate(x):
 mask=np.all(x==0,axis=2); top=np.argmax(~mask,axis=0); bottom=np.argmax(~mask[::-1],axis=0)
 # opposite wedge corners expected; robust slope estimates using central halves
 sl=[]
 for v in (top,bottom):
  for idx in (np.arange(15,225),np.arange(287,497)):
   q=v[idx]; good=(q>=2)&(q<=30)
   if good.sum()<40:continue
   i=idx[good];q=q[good];a,b=np.polyfit(i,q,1); err=np.mean(abs(q-(a*i+b)))
   if .007<abs(a)<.07 and err<.8 and np.ptp(q)>2: sl.append((a,err))
 if len(sl)<2:return None
 # top and bottom wedge have opposite slopes; image coordinate sign empirical from known image geometry
 a=sl[0][0];b=sl[-1][0]
 if a*b>=0 or abs(abs(a)-abs(b))>.006:return None
 # positive PIL rotation exposes top-left wedge, slope negative there.
 return np.degrees(np.arctan(a))
def align(x):
 x=normalize(x);z=m.observe(x);a=estimate(x)
 if a is None:return m.decode_coordinates(z),'identity'
 mask=np.all(x==0,axis=2).astype(np.uint8); best=np.mean(np.cos(2*np.pi*z/p.delta)); chosen=z; label='identity'
 for theta in (a,-a):
  A=cv2.getRotationMatrix2D((255.5,255.5),float(theta),1.);y=cv2.warpAffine(x,A,(512,512),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101);msk=cv2.warpAffine(mask,A,(512,512),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=1)
  if 0<msk.mean()<.1:y=cv2.inpaint(y,msk,3,cv2.INPAINT_TELEA)
  q=m.observe(y);s=np.mean(np.cos(2*np.pi*q/p.delta))
  if s>best+.025:best=s;chosen=q;label=str(theta)
 return m.decode_coordinates(chosen),label
rows=[]
for h in sorted(Path('data/host').glob('*.bmp')):
 if h.stem.lower()=='lenna':continue
 x=host_image(h);w=balanced(42);y,_=m.embed(x,w)
 for c in [None]+[c for c in normal60() if c.family in {'rotate_keep_size','translate','shear_affine','crop_resize'} or c.id=='N02']:
  a=y if c is None else apply_normal(y,c,42);o=m.extract(a);t=time.perf_counter();n,label=align(a);ms=1000*(time.perf_counter()-t);rows.append(dict(host=h.stem,family='clean' if c is None else c.family,case='clean' if c is None else c.id,old_ber=ber(w,o),new_ber=ber(w,n),old_nc=nc(w,o),new_nc=nc(w,n),selected=label,ms=ms))
 pd.DataFrame(rows).to_csv('/tmp/fast_align.csv',index=False);print(h.stem,flush=True)
