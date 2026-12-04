"""Actual local execution; no paper-result substitution or external platform claims."""
from pathlib import Path
import argparse, csv, json, sys, time
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np
from watermark_pipeline.benchmark.proposal import Profile, Proposal, fit_units, _CARRIERS, balanced, rgb_sse
from watermark_pipeline.benchmark.optimization import energy_budget
from watermark_pipeline.benchmark.runner import methods
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.sources import SOURCES
from watermark_pipeline.benchmark.attacks import normal60,apply_normal,normalize
from watermark_pipeline.benchmark.workflows import operational24,Engine,pixel_hash
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.shared.metrics import ber,nc,psnr,ssim

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='validation/local'); p.add_argument('--all-attacks',action='store_true',help='Run every attack on every method (slower)'); args=p.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    dev=[host_image(ROOT/'data/host'/f'{n}.bmp') for n in ('Girl','athens','butfly')]; x=host_image(ROOT/'data/host/pepper.bmp'); w=balanced(42)
    profile=Profile(_CARRIERS,14.,3.5,3.5,dict(chart='bandwise',band_units=fit_units(dev),objective='geometric_mean',budget_fraction=.7,target_psnr=50.2,integer_correction=False))
    records=[]; traces=[]; engine_status=[]
    def save():
        (out/'results.json').write_text(json.dumps(records,indent=2,allow_nan=False)); (out/'journey_traces.json').write_text(json.dumps(traces,indent=2)); (out/'operation_checks.json').write_text(json.dumps(engine_status,indent=2))
    with Engine() as eng:
        # Actual codec / browser / PDF execution, tested once independently of methods.
        for c in normal60():
            try:
                y=apply_normal(x,c,42); engine_status.append(dict(case=c.id,kind='single',status='complete',input_sha256=pixel_hash(x),output_sha256=pixel_hash(y),changed=bool(np.any(x!=y))))
            except Exception as exc: engine_status.append(dict(case=c.id,kind='single',status='failed',error=str(exc)))
        for c in operational24():
            try:
                y,trace=eng.apply(x,c)
                assert all(a['output_pixel_sha256']==b['input_pixel_sha256'] for a,b in zip(trace,trace[1:]))
                assert trace[-1]['output_pixel_sha256']==pixel_hash(y)
                engine_status.append(dict(case=c.id,kind='journey',status='complete',changed=bool(pixel_hash(x)!=pixel_hash(y))))
                traces.append(dict(method='unmarked_operation_check',case=c.id,trace=trace))
            except Exception as exc: engine_status.append(dict(case=c.id,kind='journey',status='failed',error=str(exc)))
        save()
        for mid,m in methods(FAST_METHODS,profile).items():
            try:
                # Warm-up on separate development host; never substitute its output.
                try: m.embed(dev[0],w)
                except Exception: pass
                t=time.perf_counter(); y,key=m.embed(x,w); et=1000*(time.perf_counter()-t)
                t=time.perf_counter(); pred=m.extract(y,key); dt=1000*(time.perf_counter()-t)
                clean=dict(method=mid,source_doi=SOURCES[mid][0] if mid in SOURCES else None,status='complete',case='clean',ber=ber(w,pred),nc=nc(w,pred),psnr=psnr(x,y),ssim=ssim(x,y),embed_ms=et,extract_ms=dt)
                if isinstance(m,Proposal):
                    assert rgb_sse(x,y)<=energy_budget(50.2) and np.array_equal(pred,w)
                    clean.update(m.last_audit)
                records.append(clean)
                ns=normal60() if args.all_attacks else [c for c in normal60() if c.id in {'N02','N14','N26'}]
                js=operational24() if args.all_attacks else [c for c in operational24() if c.id in {'R02','R08','R10','R13'}]
                for c in ns+js:
                    try:
                        if c in ns: yy=apply_normal(y,c,42)
                        else:
                            yy,tr=eng.apply(y,c);traces.append(dict(method=mid,case=c.id,trace=tr))
                        pred=m.extract(normalize(yy),key);records.append(dict(method=mid,case=c.id,status='complete',ber=ber(w,pred),nc=nc(w,pred)))
                    except Exception as exc: records.append(dict(method=mid,case=c.id,status='failed',error=str(exc)))
            except Exception as exc: records.append(dict(method=mid,case='clean',status='failed',error=str(exc)))
            save();print(mid,records[-1]['status'],flush=True)
    failures=sum(r['status']!='complete' for r in records+engine_status)
    print(f'Local operation checks: {len(engine_status)}; method cases: {len(records)}; failures: {failures}',flush=True)
    return int(failures>0)
if __name__=='__main__': sys.exit(main())
