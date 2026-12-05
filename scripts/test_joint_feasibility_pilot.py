#!/usr/bin/env python3
"""Deterministic local regression; no external dataset substitution."""
import sys, time, csv, copy, io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from watermark_pipeline.benchmark.proposal import Profile, Proposal, balanced, rgb_sse, InfeasibleEmbedding
from watermark_pipeline.benchmark.optimization import energy_budget
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.shared.metrics import ber,nc,psnr

def main():
    p=Profile.load(ROOT/'validation/revision/reference_profile.json'); wm=balanced(42)
    hosts=[(f.stem,np.asarray(Image.open(f).convert('RGB'))) for f in sorted((ROOT/'data/host').glob('*.bmp')) if f.stem!='lenna']
    hosts += [('black',np.zeros((512,512,3),np.uint8)),('white',np.full((512,512,3),255,np.uint8)),('gray',np.full((512,512,3),128,np.uint8)),('saturated',np.random.default_rng(42).integers(0,2,(512,512,3),dtype=np.uint8)*255)]
    conditions=[c for c in normal60() if c.id in {'N02','N14','N23','N32','N38','N44','N59'}]
    out=ROOT/'validation/joint/pilot.csv'; out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for name,x in hosts:
        for db in ((50.2,54.) if name not in {'black','white','gray','saturated'} else (50.2,)):
            for joint in (False,True):
                q=copy.deepcopy(p); q.metadata.update(target_psnr=db,joint_feasibility=joint,integer_correction=True)
                m=Proposal(q); t=time.perf_counter(); row=dict(host=name,target_psnr=db,joint=joint,status='failed')
                try:
                    y,_=m.embed(x,wm); row['embed_ms']=1000*(time.perf_counter()-t)
                    buf=io.BytesIO(); Image.fromarray(y).save(buf,format='PNG'); buf.seek(0); saved=np.array(Image.open(buf).convert('RGB'))
                    sse=rgb_sse(x,saved); pred=m.extract(saved); assert sse<=energy_budget(db) and np.array_equal(pred,wm)
                    row.update(status='complete',psnr=psnr(x,y),sse=sse,clean_ber=ber(wm,pred),clean_nc=nc(wm,pred),repair=m.last_audit.get('direct_repair',False),joint_used=m.last_audit.get('joint_feasibility',False),iterations=m.last_audit.get('joint_iterations',0))
                    preds=[m.extract(apply_normal(y,c,42)) for c in conditions]
                    row.update(single_ber=np.mean([ber(wm,b) for b in preds]),single_nc=np.mean([nc(wm,b) for b in preds]))
                except InfeasibleEmbedding as e: row.update(error=str(e),embed_ms=1000*(time.perf_counter()-t))
                rows.append(row);print(row,flush=True)
                fields=list(dict.fromkeys(k for r in rows for k in r));
                with out.open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
