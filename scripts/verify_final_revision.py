#!/usr/bin/env python3
"""Matched pilot with both manuscript logos; historical global is a control only.
No test-image selection of the production profile is performed here.
"""
import os,sys,argparse,time,json
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from watermark_pipeline.benchmark.proposal import Profile,Proposal
from watermark_pipeline.benchmark.local_fourier import MODE_UNIT_RATIOS
from watermark_pipeline.benchmark.data import payloads,host_image,payload_manifest
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.benchmark.workflows import Engine,operational24
from watermark_pipeline.benchmark.runner import stable
from watermark_pipeline.shared.metrics import ber,nc,ncc,psnr,ssim

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--host',default='airplane');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    prof=Profile.load(ROOT/'validation/consensus_pilot_profile.json'); original=Profile(**prof.as_dict()); original.metadata['spectral_basis']='global_fft';original.metadata['channel_consensus']=False;original.metadata['band_units']=(np.asarray(prof.metadata['band_units'])/MODE_UNIT_RATIOS).tolist();original=Profile(**original.as_dict()); alt=Profile(**prof.as_dict());alt.metadata['consensus_channels']='ordered'
    # Reconstruct the historical global profile from the exact mode-unit ratios.
    x=host_image(ROOT/'data/host'/f'{a.host}.bmp');hid='bundled_'+a.host;rows=[];clean=[]
    (a.output/'watermarks.json').write_text(json.dumps(payload_manifest(ROOT),indent=2))
    with Engine() as e:
        for wid,w in payloads(ROOT):
            for mid,pf in [('global_control',original),('individual_consensus',prof),('ordered_consensus_control',alt)]:
                m=Proposal(pf);r=dict(host=hid,payload=wid,method=mid,status='failed')
                try:
                    t=time.perf_counter(); y,_=m.embed(x.copy(),w.copy()); elapsed=(time.perf_counter()-t)*1000;pred=m.extract(y)
                    r.update(status='complete',psnr=psnr(x,y),ssim=ssim(x,y),clean_ber=ber(w,pred),clean_nc=nc(w,pred),certified=bool(m.last_audit.get('integer_certified')),embed_ms=elapsed)
                    for track,cs in [('normal',normal60()),('operational',operational24())]:
                        for c in cs:
                            key=dict(host=hid,payload=wid,method=mid,track=track,case=c.id,status='failed')
                            try:
                                z=apply_normal(y,c,int(stable([hid,wid,c.id,42])[:8],16)) if track=='normal' else e.apply(y,c)[0];q=m.extract(z)
                                key.update(status='complete',ber=ber(w,q),nc=nc(w,q),ncc=ncc(w,q))
                            except Exception as exc:key.update(error=repr(exc))
                            rows.append(key)
                        pd.DataFrame(rows).to_csv(a.output/'cases.csv',index=False)
                except Exception as exc:r.update(error=repr(exc))
                clean.append(r);pd.DataFrame(clean).to_csv(a.output/'clean.csv',index=False);print(r,flush=True)
    df=pd.DataFrame(rows);print(df.groupby(['method','track'])[['ber','nc']].mean(),flush=True)
if __name__=='__main__':main()
