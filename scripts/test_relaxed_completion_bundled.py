import os,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from watermark_pipeline.benchmark.proposal import Profile,Proposal,rgb_sse
from watermark_pipeline.benchmark.data import host_image,payloads
from watermark_pipeline.benchmark.optimization import energy_budget
root=Path(__file__).resolve().parents[1]; ref=root/'validation/revision'; spec=json.loads((ref/'historical_test_hosts.json').read_text()); p0=Profile.load(ref/'reference_profile.json')
os.environ['PSSP_GATE_POLICY']='relaxed'
for force in (False,True):
 n=clean=cert=0
 for h in spec:
  if h['dataset']!='bundled':continue
  x=host_image(root/'data/host'/Path(h['path']).name)
  for label,w in payloads(root,h['id'],42):
   if label not in h.get('payloads',[k for k,_ in payloads(root,h['id'],42)]):continue
   p=Profile(**p0.as_dict()); p.metadata.update(integer_correction=True,direct_repair=True,joint_feasibility=True)
   if force:p.metadata.update(target_psnr=100.,direct_repair=False)
   m=Proposal(p);y,_=m.embed(x,w);err=np.count_nonzero(m.extract(y)!=w);sse=rgb_sse(x,y)
   assert y.shape==x.shape and y.dtype==np.uint8
   assert m.last_audit['actual_clean_errors']==err and m.last_audit['actual_rgb_sse']==sse
   n+=1;clean+=err==0;cert+=err==0 and sse<=energy_budget(p.metadata['target_psnr'])
   print(force,h['id'],label,err,sse,flush=True)
 print('SUMMARY',force,n,clean,cert,flush=True)
