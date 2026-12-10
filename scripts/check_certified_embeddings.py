#!/usr/bin/env python3
"""Independent clean-only preflight for the frozen current profile and both logos.
Reports every attempted pair, without recalibrating on test hosts. Does not alter
or replace main benchmark measurements. Run after calibration in a new output.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]=os.environ.get('PSSP_NUM_THREADS','1')
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from watermark_pipeline.benchmark.data import host_image, payloads, payload_manifest, sha
from watermark_pipeline.benchmark.proposal import Profile, Proposal, rgb_sse
from watermark_pipeline.benchmark.optimization import energy_budget
from watermark_pipeline.shared.metrics import psnr, ber


def check(task):
    h,label,w,profile_dict=task
    row=dict(host=h['id'],payload=label,status='failed',measurement_status='failed',integer_certified=False); start=time.perf_counter()
    try:
        path=Path(h['path']); x=host_image(path)
        if sha(path)!=h['sha256'] or hashlib.sha256(x.tobytes()).hexdigest()!=h['pixel_sha256']:
            raise ValueError('Manifest fingerprint mismatch')
        model=Proposal(Profile(**profile_dict)); y,_=model.embed(x,w)
        exact=bool(np.array_equal(model.extract(y),w)); sse=rgb_sse(x,y)
        floor=float(model.profile.metadata['target_psnr'])
        certified=bool(exact and sse<=energy_budget(floor) and model.last_audit.get('integer_certified'))
        row.update(psnr=psnr(x,y),clean_ber=ber(w,model.extract(y)),rgb_sse=sse,integer_certified=certified,minimum_psnr=floor,initial_projection_energy_saved=model.last_audit.get('initial_projection_energy_saved'),initial_projection_saving_ratio=model.last_audit.get('initial_projection_saving_ratio'))
        # Legacy status remains certificate-specific for old notebooks.
        row.update(measurement_status='complete',status='complete' if certified else 'not_certified',certificate_status='passed' if certified else 'not_certified')
    except Exception as exc: row['error']=f'{type(exc).__name__}: {exc}'
    row['elapsed_s']=time.perf_counter()-start
    return row


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',type=Path,required=True); ap.add_argument('--profile',type=Path,required=True); ap.add_argument('--output',type=Path,default=Path('certified_embeddings.csv')); ap.add_argument('--workers',type=int,default=1); args=ap.parse_args()
    manifest=json.loads(args.manifest.read_text()); p=Profile.load(args.profile)
    if 'watermarks' in manifest and manifest['watermarks']!=payload_manifest(ROOT):
        raise ValueError('Manifest watermark fingerprint mismatch')
    # Calibration metadata is not needed by worker embeddings.
    from watermark_pipeline.benchmark.runner import profile_identity
    md=profile_identity(p); pdict=p.as_dict(); pdict['metadata']={k:v for k,v in p.metadata.items() if k in md}
    hosts=[h for h in manifest['hosts'] if h['split']=='test']; tasks=[(h,label,w,pdict) for h in hosts for label,w in payloads(ROOT,h['id'],manifest.get('seed',42))]
    if not tasks: raise ValueError('No test pairs in manifest')
    args.output.parent.mkdir(parents=True,exist_ok=True); rows=[]
    def consume(results):
        for row in results:
            rows.append(row); pd.DataFrame(rows).to_csv(args.output,index=False)
            print(f"{row['host']} {row['payload']}: {row['status']}",flush=True)
    if args.workers>1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(args.workers) as pool: consume(pool.imap_unordered(check,tasks))
    else: consume(map(check,tasks))
    measured=sum(r['measurement_status']=='complete' for r in rows)
    done=sum(r['integer_certified'] for r in rows)
    print(f'Measured: {measured}/{len(tasks)}; certified: {done}/{len(tasks)}',flush=True)
    return int(measured!=len(tasks))

if __name__=='__main__': sys.exit(main())
