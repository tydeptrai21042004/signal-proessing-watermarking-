#!/usr/bin/env python3
"""Actual smoke of the reviewer expansion using the fixed previous pilot profile."""
import os,sys,argparse
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from watermark_pipeline.benchmark.proposal import Profile
from watermark_pipeline.benchmark.data import sha,host_image
from watermark_pipeline.benchmark.workflows import pixel_hash
from watermark_pipeline.benchmark.reviewer_experiments import mechanism_experiment,order_experiment,reviewer_analysis
from watermark_pipeline.benchmark.runner import run
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.pairing_audit import audit_pairs

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='validation/reviewer_expansion_run');a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    profile=Profile.load(ROOT/'validation/consensus_pilot_profile.json'); hosts=[]
    for name in ('airplane','pepper','house','safari'):
        path=ROOT/'data/host'/f'{name}.bmp';hosts.append(dict(path=str(path),id='bundled_'+name,dataset='bundled',split='test',sha256=sha(path),pixel_sha256=pixel_hash(host_image(path))))
    manifest={'hosts':hosts,'seed':42,'mode':'pilot','payload_protocol':'original_two_logos_v1'}
    mechanism_experiment(manifest,profile,out,4)
    s=run(ROOT,manifest,profile,out/'common_smoke',FAST_METHODS,'all',42,1,None,None,1,{'clean','N02','R02'});frame=s.frame();s.db.close()
    assert len(frame)==48 and (frame.status=='complete').all()
    assert audit_pairs(frame,expected_pairs=2,tracks=('clean',))['fingerprints_verified']
    for _,g in frame.groupby(['host','payload','track','case','seed']):
        assert len(g)==8 and g.host_pixel_sha256.nunique()==g.watermark_sha256.nunique()==g.attack_seed.nunique()==1
    reviewer_analysis(out/'common_smoke',frame);order_experiment(ROOT,manifest,profile,out,42,1,1)
    print('Reviewer expansion smoke finished; inspect coverage, not just the exit code.')
if __name__=='__main__':main()
