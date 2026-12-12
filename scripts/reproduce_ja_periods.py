import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from watermark_pipeline.benchmark.ja_pssp import JourneyProjection as MinEnergy
from watermark_pipeline.benchmark.attacks import normalize
from watermark_pipeline.benchmark.workflows import Engine
from skimage import data
from watermark_pipeline.benchmark.workflows import Workflow
from PIL import Image,ImageOps
# Development-only calibration of empirical parity risk per mode; actual codecs, independent photographs.
def calibrate():
 m=MinEnergy(32,24,.1);rows=[];bank=[Workflow('s1','dev',(('resize',{'side':448}),('jpeg',{'quality':78}))),Workflow('s2','dev',(('resize',{'side':304}),('webp',{'quality':78}))),Workflow('s3','dev',(('jpeg',{'quality':83}),('webp',{'quality':77}))),Workflow('s4','dev',(('resize',{'side':208}),('jpeg',{'quality':83}))),Workflow('s5','dev',(('resize',{'side':384}),('jpeg',{'quality':84})))];rng=np.random.default_rng(94)
 with Engine() as en:
  for name in ['astronaut','coffee','chelsea','rocket']:
   x=np.array(ImageOps.fit(Image.fromarray(getattr(data,name)()).convert('RGB'),(512,512),method=Image.Resampling.LANCZOS));b=rng.integers(0,2,4096);y=m.embed(x,b);z=m.coords(y)
   for j in bank:
    a=m.coords(normalize(en.apply(y,j)[0]));rows.append((a-z).reshape(-1,16))
 e=np.concatenate(rows); ds=np.arange(14,35,.5); risk=np.array([np.mean(.45*(np.cos(np.pi*(e/d+.1))<0)+.45*(np.cos(np.pi*(e/d-.1))<0)+.1*(np.cos(np.pi*e/d)<0),axis=0) for d in ds]);cost=ds**2
 # Constrained multiple-choice DP with integerized squared periods, same average energy as delta24.
 budget=16*24**2; dp=np.full(budget+1,np.inf);dp[0]=0;hist=[]
 for i in range(16):
  nd=np.full_like(dp,np.inf);choice=np.full(budget+1,-1,int)
  for j,c in enumerate(np.ceil(cost).astype(int)):
   vv=dp[:-c]+risk[j,i];good=vv<nd[c:];nd[c:][good]=vv[good];choice[c:][good]=j
  dp=nd;hist.append(choice)
 q=int(dp.argmin());out=[]
 for i in range(15,-1,-1):
  j=hist[i][q];out.append(ds[j]);q-=int(np.ceil(cost[j]))
 d=np.array(out[::-1]);print('Periods:',d,'RMS',np.sqrt(np.mean(d*d)),flush=True);return d

if __name__=="__main__":
 import json
 print(json.dumps(calibrate().tolist()))
