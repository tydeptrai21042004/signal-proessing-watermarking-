#!/usr/bin/env python3
"""Exact historical regression (six failures or all 64 pairs) with source and normalized pixel hashes checked.
Run against the dataset directory produced by the original Kaggle experiment.
No host or profile substitution is permitted.
"""
import argparse,hashlib,json,sys,time,io
from PIL import Image
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from watermark_pipeline.benchmark.data import host_image,payloads,sha
from watermark_pipeline.benchmark.proposal import Profile,Proposal,rgb_sse,gate_policy,balanced
from watermark_pipeline.benchmark.optimization import energy_budget
from watermark_pipeline.shared.metrics import ber,nc,psnr

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data-dir',type=Path,required=True);parser.add_argument('--output',type=Path,default=Path('embedding_regression.csv'));parser.add_argument('--all-original',action='store_true',help='all 64 historical test pairs');args=parser.parse_args()
    ref=ROOT/'validation/revision';profile=Profile.load(ref/'reference_profile.json');profile.metadata.update(integer_correction=True,direct_repair=True,joint_feasibility=True);spec=json.loads((ref/('historical_test_hosts.json' if args.all_original else 'failed_cases.json')).read_text());rows=[]
    for h in spec:
        path=(ROOT/'data/host' if h['dataset']=='bundled' else args.data_dir/h['dataset'])/Path(h['path']).name
        legacy_index=int(hashlib.sha256(h['id'].encode()).hexdigest(),16)%2
        for label in h.get('payloads',[f'logo{legacy_index+1}',f'random{legacy_index+1}']):
            row={'host':h['id'],'payload':label,'status':'failed'};t=time.perf_counter()
            try:
                if sha(path)!=h['sha256']:raise ValueError('File hash mismatch')
                x=host_image(path)
                if hashlib.sha256(x.tobytes()).hexdigest()!=h['pixel_sha256']:raise ValueError('Normalized pixel hash mismatch')
                w={**dict(payloads(ROOT,h['id'],42)), 'random1':balanced(42),'random2':balanced(43)}[label];row['payload_sha256']=hashlib.sha256(w.tobytes()).hexdigest();m=Proposal(profile);y,_=m.embed(x,w)
                buf=io.BytesIO();Image.fromarray(y).save(buf,format='PNG');buf.seek(0);y=np.asarray(Image.open(buf).convert('RGB'));pred=m.extract(y);sse=rgb_sse(x,y)
                certified=bool(sse<=energy_budget(50.2) and np.array_equal(pred,w))
                row.update(image_generated=True,clean_exact=bool(np.array_equal(pred,w)),requested_psnr_met=bool(sse<=energy_budget(50.2)),integer_certified=certified,gate_policy=gate_policy(),relaxed_fallback=m.last_audit.get('relaxed_fallback',False),strict_rejection_reason=m.last_audit.get('strict_rejection_reason',''))
                if not certified and gate_policy()=='strict':raise ValueError('Final independent certificate failed')
                row.update(status='complete',psnr=psnr(x,y),ber=ber(w,pred),nc=nc(w,pred),rgb_sse=sse,repair_used=m.last_audit.get('direct_repair',False),joint_used=m.last_audit.get('joint_feasibility',False),joint_iterations=m.last_audit.get('joint_iterations',0))
            except Exception as e:row['error']=f'{type(e).__name__}: {e}'
            row['elapsed_ms']=1000*(time.perf_counter()-t);rows.append(row)
            args.output.parent.mkdir(exist_ok=True,parents=True);tmp=args.output.with_suffix('.tmp.csv');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(args.output)
    print(pd.DataFrame(rows).to_string(index=False));return int(len(rows)!=(64 if args.all_original else 6) or any(r['status']!='complete' for r in rows))
if __name__=='__main__':sys.exit(main())
