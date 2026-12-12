#!/usr/bin/env python3
"""One-host end-to-end integration smoke with both actual watermark assets."""
import argparse,os,sys
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from watermark_pipeline.benchmark.data import prepare
from watermark_pipeline.benchmark.active_proposal import Profile
from watermark_pipeline.benchmark.runner import run
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.extended import math_validation
from watermark_pipeline.benchmark.reviewer_experiments import mechanism_experiment
from watermark_pipeline.benchmark.baseline_validation import validate

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',default='validation/ja_pssp_smoke');a=p.parse_args();out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=prepare(ROOT,out/'data'); profile=Profile()
    store=run(ROOT,manifest,profile,out,FAST_METHODS,'all',max_hosts=1,condition_ids={'clean','N02','R02'},workers=1)
    frame=store.frame();store.db.close(); print(frame[['method','payload','track','case','status','ber','clean_psnr']].to_string(index=False))
    math_validation(ROOT,manifest,profile,out,42);mechanism_experiment(manifest,profile,out,1);validate(ROOT,manifest,out,max_hosts=1)
    # Technical completeness only; unfavorable scientific results are retained.
    return 0 if len(frame)==48 and frame.status.eq('complete').all() else 2
if __name__=='__main__':sys.exit(main())
