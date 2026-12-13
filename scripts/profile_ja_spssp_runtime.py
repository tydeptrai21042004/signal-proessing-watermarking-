#!/usr/bin/env python3
"""Measure the actual production receiver on bundled images, including nulls.
Diagnostic timing only: no thresholds, cases or detector paths change.
"""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[name]='1'
import argparse,sys,time,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from watermark_pipeline.benchmark.active_proposal import Proposal,benchmark_nonce
from watermark_pipeline.benchmark.data import host_image,payloads
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.benchmark.workflows import Engine,operational24
from watermark_pipeline.benchmark.fast_runtime import worker_count
from watermark_pipeline.shared.metrics import ber,nc,psnr

def work(name):
    cv2.setNumThreads(1);x=host_image(ROOT/'data/host'/f'{name}.bmp');m=Proposal();w=payloads(ROOT)[0][1];y,k=m.embed(x,w);q=psnr(x,y);rows=[]
    with Engine() as e:
        cases=[('clean',y,k,True),('null',x,benchmark_nonce(x),False)]+[(c.id,apply_normal(y,c,42),k,True) for c in normal60() if c.id in {'N02','N35','N47','N50'}]+[(c.id,e.apply(y,c)[0],k,True) for c in operational24() if c.id in {'R02','R08','R11','R14','R17','R23'}]
    for cid,z,nonce,positive in cases:
        t=time.perf_counter();pred=m.extract(z,nonce);elapsed=time.perf_counter()-t
        rows.append(dict(host=name,case=cid,seconds=elapsed,positive=positive,psnr=q if positive else None,nc=nc(w,pred) if positive else None,ber=ber(w,pred) if positive else None))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',default='auto');p.add_argument('--output',default='ja_spssp_runtime_pilot.json');a=p.parse_args();workers=worker_count(a.workers);t=time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(workers,4)) as ex:rows=[r for rr in ex.map(work,['house','baboon','athens','sailboat']) for r in rr]
    out={'workers':min(workers,4),'elapsed_seconds':time.perf_counter()-t,'receiver_seconds_mean':float(np.mean([r['seconds'] for r in rows])),'null_seconds_mean':float(np.mean([r['seconds'] for r in rows if not r['positive']])),'cases':rows,'scope':'Small local timing pilot; no full-Kaggle runtime guarantee.'};Path(a.output).write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='cases'},indent=2))
if __name__=='__main__':main()
