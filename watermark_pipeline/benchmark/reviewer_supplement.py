#!/usr/bin/env python3
"""Integrated reviewer studies using the main benchmark dataset and calibrated profile."""
import os
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
import argparse, csv, hashlib, json, math, sys, time, zipfile, shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from io import BytesIO
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageOps
from scipy.fft import dctn
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2]
from watermark_pipeline.benchmark.active_proposal import Profile,Proposal,benchmark_nonce,key_fingerprint
from watermark_pipeline.benchmark.data import prepare,host_image,payloads,sha
from watermark_pipeline.benchmark.runner import code_hash,conditions,apply,stable as main_stable
from watermark_pipeline.benchmark.workflows import Engine
from watermark_pipeline.benchmark.detection import evaluate
from watermark_pipeline.benchmark.attacks import normalize
from watermark_pipeline.benchmark.canonical_receiver import matrix
from watermark_pipeline.shared.metrics import psnr,ssim,nc,ber
from .reviewer_negatives import selective, case_plan, coverage_plan
from .fast_runtime import progress, atomic_json

HERE=Path(__file__).resolve().parent
# Fixed, predeclared subsets; no selecting on the test outcomes.
POS_CASES=('clean','N02','N14','N23','N25','N36','N41','N45','R02','R08','R12','R17','R23')
DET_CASES=('clean','N02','R02')
SEED=42

def read(p): return json.loads(Path(p).read_text())
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,allow_nan=False,sort_keys=True));t.replace(p)
def hashbytes(b):return hashlib.sha256(b).hexdigest()
def stable(x):return hashbytes(json.dumps(x,sort_keys=True,separators=(',',':')).encode())
def seed_for(*args):return int(stable(args)[:8],16)
def balanced(seed):
    b=np.r_[np.zeros(2048,np.uint8),np.full(2048,255,np.uint8)];np.random.default_rng(seed).shuffle(b);return b.reshape(64,64)
@lru_cache(maxsize=1)
def refs():return dict(payloads(ROOT))|{f'random{i}':balanced(seed_for('supplement-payload',SEED,i)) for i in range(1,4)}
def bits(x):return np.asarray(x).ravel()>0
def pack(x):return np.packbits(bits(x)).tobytes().hex()
def unpack(x):return np.unpackbits(np.frombuffer(bytes.fromhex(x),dtype=np.uint8)).astype(bool)
def select_cases(ids):
    lookup={c.id:(t,c) for t,c in conditions('all')};return [lookup[i] for i in ids]
def finite(x):return float(x) if np.isfinite(x) else None

def margin_stats(q,truth,h,d):
    """Signed distance to the nearest *correct-parity* cell boundary, coefficient units."""
    err=np.abs(q-(truth+2*np.rint((q-truth)/2)))
    margin=(.5-err)*np.broadcast_to(d,q.shape)
    return {'mean_margin':float(margin.mean()),'min_margin':float(margin.min()),
            **{f'q{p:02d}':float(np.percentile(margin,p)) for p in (1,5,25,50,75,95,99)},
            'safe_membership':float(np.mean(err<=h+1e-7)),'correct_parity':float(np.mean((np.cos(np.pi*q)<0)==truth)),
            'hist_edges':[-1e9,-25,-15,-10,-5,-2,0,2,5,8,10,12,15,25,1e9],
            'hist_counts':np.histogram(margin,bins=[-1e9,-25,-15,-10,-5,-2,0,2,5,8,10,12,15,25,1e9])[0].tolist()}

def canonical_q(method,image):
    """Reconstruct receiver coordinates after its actual fitted geometry/gain, not oracle registration."""
    m=method.model;H,W=image.shape[:2];M=np.array(m.alignment,np.float32)
    l=np.einsum('ijk,k->ij',np.asarray(image,dtype=np.float32),np.array([.299,.587,.114],np.float32))*np.float32(np.sqrt(3))
    ratio=np.array([W/512,H/512],np.float32);M2=M*ratio[:,None];M2[:,2]+=(ratio-1)/2
    z=l if H==W==512 and np.array_equal(M,matrix(np.eye(2))) else cv2.warpAffine(l,M2,(512,512),flags=m.interp|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
    d=dctn(z.reshape(m.t,m.n,m.t,m.n).transpose(0,2,1,3),axes=(-2,-1),norm='ortho')[:,:,m.ix[0],m.ix[1]]/m.d
    rad=(np.sum(m.ix**2,axis=0)/16.).astype(np.float32)
    a=method.last_decode['photometric_gain'];tau=method.last_decode['spectral_attenuation']
    return d/(a*np.exp(-tau*rad))-m.u

def guarded_reference(q,b,h):
    """Independent brute-force candidate interval projection; tie order follows canonical center."""
    center=b+2*np.rint((q-b)/2)
    candidates=np.stack([np.clip(q,center+j-h,center+j+h) for j in (0,-2,2)])
    distance=np.abs(candidates-q); best=distance.min(axis=0); choice=np.argmax(distance<=best+1e-12,axis=0)
    return np.take_along_axis(candidates,choice[None,...],axis=0)[0]

def calibrate_point(profile,hosts,watermarks,target):
    """Match only NEW control to frozen proposal's measured development mean PSNR."""
    def quality(p):
        method=Proposal(p);scores=[]
        for host in hosts:
            x=host_image(host['path'])
            for w in watermarks:
                y,k=method.embed(x,w);scores.append(psnr(x,y))
        return float(np.mean(scores))
    d=np.asarray(profile.core.period);trials=[];best=None
    for i in range(7):
        p=profile.modified(period=d.tolist(),half_width=0.);q=quality(p)
        row={'period':d.tolist(),'dev_psnr':q,'target':target,'error':q-target};trials.append(row)
        if best is None or abs(row['error'])<abs(best['error']):best=row
        if abs(q-target)<=.05:break
        d=np.clip(d*10**((q-target)/20),.1,1000)
    return profile.modified(period=best['period'],half_width=0.),trials

def checked_host(h):
    x=host_image(h['path'])
    if hashbytes(x.tobytes())!=h['pixel_sha256']:raise ValueError('Host pixel hash mismatch: '+h['id'])
    return x

def task_positive(task):
    h,label,variant,pdict,caseids=task
    x=checked_host(h);w=refs()[label];method=Proposal(Profile(**pdict));y,nonce=method.embed(x,w)
    m=method.model;truth=(bits(w)^method.mask).reshape(m.u.shape)
    q0=m.coords(x)/m.d-m.u;target=m.target/m.d-m.u
    eq=float(np.max(np.abs(guarded_reference(q0,truth,m.h)-target)))
    energy=float(np.sum((m.target-m.coords(x))**2)/(3*np.sum(np.array([.299,.587,.114])**2)))
    info={'host':h['id'],'dataset':h['dataset'],'payload':label,'variant':variant,'period':list(method.profile.core.period),'half_width':m.h,'psnr':finite(psnr(x,y)),'ssim':ssim(x,y),'continuous_rgb_sse':energy,'integer_rgb_sse':method.last_audit['rgb_sse'],'guarded_equivalence_max_abs_normalized':eq,'guarded_equivalence_verified':bool(eq<=1e-7),'nonce':nonce.hex(),'continuous_margin':margin_stats(target,truth,m.h,m.d),'integer_margin':margin_stats(m.coords(y)/m.d-m.u,truth,m.h,m.d)}
    rows=[]
    with Engine() as engine:
        for t,c in select_cases(caseids):
            r={'track':t,'case':c.id,'family':c.family}
            try:
                img,_=apply(engine,y,t,c,int(main_stable([h['id'],label,c.id,SEED])[:8],16));pred=method.extract(img,nonce)
                q=canonical_q(method,img); expected=(np.cos(np.pi*q)<0).ravel()^method.mask
                if not np.array_equal(expected,bits(pred)):raise RuntimeError('Canonical coordinate reconstruction mismatch')
                r.update(status='complete',nc=nc(w,pred),ber=ber(w,pred),prediction=pack(pred),receiver_margin=margin_stats(q,truth,m.h,m.d),receiver_coverage=method.model.coverage)
            except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}')
            rows.append(r)
    return {'embedding':info,'cases':rows,'status':'complete' if all(r['status']=='complete' for r in rows) else 'failed'}

def task_negative(task):
    h,pdict,caseids=task;x=checked_host(h);m=Proposal(Profile(**pdict));nonce=benchmark_nonce(x);rows=[]
    with Engine() as engine:
        for t,c in select_cases(caseids):
            r={'host':h['id'],'split':h['split'],'dataset':h['dataset'],'track':t,'case':c.id}
            try:
                img,_=apply(engine,x,t,c,int(main_stable([h['id'],c.id,SEED])[:8],16));pred=bits(m.extract(img,nonce));scores={k:float(np.mean(pred==bits(w))) for k,w in refs().items()};r.update(status='complete',scores=scores,bank_max=max(scores.values()))
            except Exception as e:r.update(status='failed',error=f'{type(e).__name__}: {e}')
            rows.append(r)
    return {'cases':rows,'status':'complete' if all(r['status']=='complete' for r in rows) else 'failed'}

def worker(item):
    path,kind,task=item;path=Path(path)
    if path.exists():
        previous=read(path)
        if previous.get('status')=='complete':return 'cached'
    try:r=(task_positive if kind=='positive' else task_negative)(task)
    except Exception as e:r={'status':'failed','error':f'{type(e).__name__}: {e}','task_host':task[0]['id']}
    dump(path,r);return r['status']

def run_tasks(out,kind,tasks,workers):
    folder=out/'cache'/kind;folder.mkdir(parents=True,exist_ok=True)
    items=[(str(folder/(stable(task)+'.json')),kind,task) for task in tasks];counts={}
    with ProcessPoolExecutor(max_workers=workers,initializer=init_worker) as pool:
        for i,s in enumerate(pool.map(worker,items,chunksize=1),1):
            counts[s]=counts.get(s,0)+1
            if i%20==0 or i==len(items):print(f'{kind}: {i}/{len(items)} {counts}',flush=True)
    return [read(p) for p,_,_ in items]
def init_worker():cv2.setNumThreads(1)

def cp_upper(k,n):return 1. if k==n else float(beta.ppf(.975,k+1,n-k))
def conservative_threshold(cal,alpha):
    """Highest allowed exceedance count with calibration binomial upper bound <= alpha.
    Order statistic selected solely from calibration. Test CI remains independent.
    If no finite order statistic is supported, abstain instead of claiming compliance.
    """
    s=np.sort(np.asarray(cal,float));n=len(s)
    if not n or cp_upper(0,n)>alpha:return float('inf')
    lo,hi=0,n-1
    while lo<hi:
        mid=(lo+hi+1)//2
        if cp_upper(mid,n)<=alpha:lo=mid
        else:hi=mid-1
    return float(s[n-lo-1])

def detection_row(cal,test,pos,alpha):
    t=conservative_threshold(cal,alpha);r=evaluate(cal,test,pos,alpha)
    fp=int(np.sum(np.asarray(test)>t));tp=int(np.sum(np.asarray(pos)>t));n=len(test);p=len(pos)
    return {'target_fpr':alpha,'threshold':finite(t),'threshold_supported':bool(np.isfinite(t)),
       'calibration_n':len(cal),'negative_n':n,'positive_n':p,'fp':fp if np.isfinite(t) else None,'tp':tp if np.isfinite(t) else None,'observed_fpr':fp/n if np.isfinite(t) else None,'tpr':tp/p if np.isfinite(t) else None,
       'fpr_ci_low':(0. if fp==0 else float(beta.ppf(.025,fp,n-fp+1))) if np.isfinite(t) else None,'fpr_ci_high':cp_upper(fp,n) if np.isfinite(t) else None,
       'tpr_ci_low':(0. if tp==0 else float(beta.ppf(.025,tp,p-tp+1))) if np.isfinite(t) else None,'tpr_ci_high':cp_upper(tp,p) if np.isfinite(t) else None,
       'roc_auc':r['roc_auc'],'pr_auc':r['pr_auc'],'target_supported_on_test':bool(np.isfinite(t) and cp_upper(fp,n)<=alpha), 'operating_point_status':'measured' if np.isfinite(t) else 'unsupported_calibration_abstain'}

def wrong_candidates(truth,seed):
    rng=np.random.default_rng(seed)
    for i in range(32):yield 'independent_balanced',f'random{i}',bits(balanced(int(rng.integers(2**32))))
    yield 'complement','complement',~truth
    for f in (.10,.25):
        for i in range(8):
            w=truth.copy();w[rng.choice(4096,round(f*4096),replace=False)]^=True;yield f'correlated_flip_{f}',str(i),w
    for label,w in refs().items():
        if not np.array_equal(bits(w),truth):yield 'other_registered_reference',label,bits(w)

def write_csv(path,rows):
    path=Path(path);pd.DataFrame(rows).to_csv(path,index=False)

def reports(out,positive,negative,expected_neg,expected_pos):
    embed=[];case=[];margins=[];pr=[];nr=[]
    for item in positive:
        if 'embedding' not in item:continue
        e=item['embedding']; base={k:v for k,v in e.items() if k not in ('continuous_margin','integer_margin')};embed.append(base)
        key={k:e[k] for k in ('host','dataset','payload','variant')}
        for stage in ('continuous_margin','integer_margin'):margins.append({**key,'stage':stage,'case':'clean',**e[stage]})
        for r in item['cases']:
            case.append({**key,**{k:v for k,v in r.items() if k not in ('prediction','receiver_margin')}})
            if r['status']=='complete':
                margins.append({**key,'stage':'canonical_receiver','case':r['case'],**r['receiver_margin'],'coverage':r['receiver_coverage']})
                if e['variant']=='proposal' and r['case'] in DET_CASES:pr.append({**key,**r})
    for item in negative:nr.extend(item.get('cases',[]))
    write_csv(out/'guarded_equivalence.csv',[{k:e[k] for k in ('host','payload','variant','half_width','guarded_equivalence_max_abs_normalized','guarded_equivalence_verified')} for e in embed]);write_csv(out/'embedding_results.csv',embed);write_csv(out/'attack_results.csv',case);write_csv(out/'margin_distributions.csv',margins)
    # Raw predictions support recalculation; one row per host/payload/condition.
    write_csv(out/'positive_detection_predictions.csv',[{k:v for k,v in r.items() if k!='receiver_margin'} for r in pr]);write_csv(out/'negative_scores.csv',[{**{k:v for k,v in r.items() if k!='scores'},**r.get('scores',{})} for r in nr])
    if case:
        f=pd.DataFrame(case);ok=f[f.status=='complete'];
        if len(ok):ok.groupby(['variant','payload','track'])[['nc','ber']].agg(['count','mean']).to_csv(out/'robustness_summary.csv')
    if embed and case:
        e=pd.DataFrame(embed);f=pd.DataFrame(case);f=f[f.status=='complete'].merge(e[['host','payload','variant','psnr']],on=['host','payload','variant']);a=f[f.variant=='proposal'];b=f[f.variant=='point_qim'];j=a.merge(b,on=['host','payload','case','track'],suffixes=('_proposal','_point'));j['psnr_difference']=j.psnr_proposal-j.psnr_point;j['within_0_5_db']=j.psnr_difference.abs()<=.5;j['nc_difference']=j.nc_proposal-j.nc_point;j.to_csv(out/'new_qim_paired_comparison.csv',index=False)
        if len(j):
            j.groupby(['track','within_0_5_db'])[['nc_proposal','nc_point','nc_difference','psnr_difference']].agg(['count','mean']).to_csv(out/'new_qim_paired_summary.csv')
    det=[];wrong=[];coverage=[]
    for cid in DET_CASES:
        n=[r for r in nr if r['case']==cid and r['status']=='complete'];p=[r for r in pr if r['case']==cid]
        ec,et=expected_neg[cid]
        cal=[r for r in n if r['split']=='negative_calibration'];test=[r for r in n if r['split']=='negative_test'];coverage.append({'case':cid,'calibration_complete':len(cal),'test_complete':len(test),'expected_calibration':ec,'expected_test':et})
        if len(cal)!=ec or len(test)!=et or len(p)!=expected_pos*len(refs()) or not cal or not test:continue
        # Fixed bank max controls multiplicity over the declared five references.
        for label in [*refs(),'bank_max']:
            sc=lambda r:r['bank_max'] if label=='bank_max' else r['scores'][label]
            selected=[r for r in p if label=='bank_max' or r['payload']==label]
            # Bank positives score maximum over refs; CI uses one fixed payload per host for independence.
            if label=='bank_max':selected=[r for r in selected if r['payload']=='logo1']
            if not selected:continue
            scores=[max(np.mean(unpack(r['prediction'])==bits(w)) for w in refs().values()) if label=='bank_max' else np.mean(unpack(r['prediction'])==bits(refs()[label])) for r in selected]
            for alpha in (.01,.001):
                d=detection_row([sc(r) for r in cal],[sc(r) for r in test],scores,alpha);det.append({'case':cid,'reference':label,**d})
                if label!='bank_max':continue
                threshold=d['threshold'] if d['threshold'] is not None else float('inf')
                for r in p:
                    pred=unpack(r['prediction']);truth=bits(refs()[r['payload']]);bank={k:float(np.mean(pred==bits(w))) for k,w in refs().items()};winner=max(bank,key=bank.get);unique=sum(v==bank[winner] for v in bank.values())==1
                    for cat,l,w in wrong_candidates(truth,seed_for(r['host'],r['payload'],'wrong-ref')):
                        score=float(np.mean(pred==w));wrong.append({'host':r['host'],'payload':r['payload'],'case':cid,'alpha':alpha,'category':cat,'reference':l,'truth_agreement':float(np.mean(w==truth)),'score':score,'accepted':int(score>threshold) if d['threshold_supported'] else None,'correct_bank_identification':int(unique and winner==r['payload'] and bank[winner]>threshold) if d['threshold_supported'] else None,'threshold_supported':d['threshold_supported']})
    write_csv(out/'detection_coverage.csv',coverage);write_csv(out/'detection_results.csv',det);write_csv(out/'wrong_message_scores.csv',wrong)
    if wrong:
        f=pd.DataFrame(wrong);f['accepted']=pd.to_numeric(f['accepted'],errors='coerce');f['correct_bank_identification']=pd.to_numeric(f['correct_bank_identification'],errors='coerce');f.groupby(['case','alpha','category']).agg(references=('accepted','size'),threshold_evaluated=('accepted','count'),acceptance=('accepted','mean'),mean_score=('score','mean')).to_csv(out/'wrong_message_summary.csv')
        f.groupby(['case','alpha','category','host']).accepted.max().groupby(['case','alpha','category']).agg(hosts='size',host_any_acceptance='mean').to_csv(out/'wrong_message_host_summary.csv')
        f.groupby(['case','alpha','host','payload']).correct_bank_identification.first().groupby(['case','alpha']).agg(['count','mean']).to_csv(out/'bank_identification_summary.csv')
    return coverage

def baseline_checks(manifest,profile,out,limit):
    import subprocess
    from watermark_pipeline.benchmark.baseline_validation import validate
    from watermark_pipeline.benchmark.sources import SOURCES
    from watermark_pipeline.benchmark.runner import make_baseline
    target=out/'baseline_validation';target.mkdir(exist_ok=True);dump(target/'public_profile.json',profile.as_dict())
    p=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_cj_baseline_equations.py','-v'],cwd=ROOT,capture_output=True,text=True)
    (target/'equation_tests.log').write_text(p.stdout+p.stderr)
    # Existing independent equations and dedicated native-capacity diagnostics, no changes to ranked adapters.
    validate(ROOT,manifest,target,max_hosts=limit)
    checks={'dc_dm':'test_dc_coset','hess_nha2023':'test_hessenberg','camd_qim2024':'test_lattice','hahn_dm2026':'test_hahn','entropy_lqim2018':'test_wavelet_and_companding','interblock_dct2023':'test_interblock_and_pn','hamidi_dft_dct2018':'test_interblock_and_pn'}
    records=[]
    for mid,(doi,pdf,section) in SOURCES.items():
        m=make_baseline(mid);name=checks[mid];ok=any(line.startswith(name+' ') and line.endswith('... ok') for line in p.stderr.splitlines());records.append({'method':mid,'doi':doi,'source_section':section,'source_pdf':pdf,'equation_test':name,'equation_test_pass':ok,'adapter_defaults':json.dumps(m.benchmark_parameters,sort_keys=True),'frozen_ranked_parameters':json.dumps(profile.metadata.get('baseline_parameters',{}).get(mid,{}),sort_keys=True),'native_paper_reproduction_verified':False,'scope':'Equation check plus measured adapter/native-capacity diagnostics; see original docs/baseline_fidelity_audit.md'})
    write_csv(target/'source_equation_audit.csv',records)
    f=pd.read_csv(target/'baseline_validation.csv');return {'unit_test_exit_code':p.returncode,'records':len(f),'failed':int((f.status!='complete').sum()),'native_reproduction_verified':False}

def run_supplement(manifest, profile, data_dir, main_out, workers=4, negative_mode='budget',
                   smoke=False, annotations=None, train_archive=None, download_workers=12):
    """Run all six studies using the same calibrated profile as the primary benchmark.

    Keep controls and extra payloads out of all_cases.csv and the ranked registry.
    All measurement identities are bound to the actual profile, manifest and source.
    """
    from types import SimpleNamespace
    from collections import Counter
    started=time.monotonic(); main_out=Path(main_out).resolve(); out=main_out/'reviewer_supplement'
    out.mkdir(parents=True,exist_ok=True)
    a=SimpleNamespace(data_dir=Path(data_dir).resolve(), workers=workers, negative_mode=negative_mode,
        smoke=smoke, annotations=annotations, train_archive=train_archive, download_workers=download_workers,
        clean_per_split=4000, stage='all', shard_index=0, shards=1)
    if workers<1 or download_workers<1 or negative_mode not in ('budget','existing'):
        raise ValueError('Invalid reviewer supplement configuration')
    if manifest['seed']!=SEED:
        raise ValueError('Reviewer supplement currently supports the declared seed 42 only')
    if profile.metadata.get('key_fingerprint')!=key_fingerprint():
        raise RuntimeError('Calibrated profile key mismatch')
    # Require the same original two-logo protocol, but derive inputs from the actual main run.
    from .data import payload_manifest
    if manifest.get('watermarks')!=payload_manifest(ROOT):raise RuntimeError('Watermark manifest mismatch')
    test=[h for h in manifest['hosts'] if h['split']=='test'];dev=[h for h in manifest['hosts'] if h['split']=='development'];neg=[h for h in manifest['hosts'] if h['split'].startswith('negative_')]
    if smoke:
        test=test[:1];dev=dev[:1];neg=[next(h for h in neg if h['split']==split) for split in ('negative_calibration','negative_test')]
    else:
        counts=Counter(h['split'] for h in manifest['hosts'])
        if counts!= {'test':32,'development':20,'negative_calibration':1100,'negative_test':3800}:
            raise RuntimeError('Publication supplement requires the main fast-protocol dataset; use smoke only for a pilot')
    # Use paths verified by the main dataset loader; copy profile for provenance.
    profile_snapshot=out/'supplement_profile.json'
    profile_digest=hashbytes(json.dumps(profile.as_dict(),allow_nan=False,sort_keys=True).encode())
    # Independent identity: downloading extra negatives must not invalidate
    # completed positive/validation tasks on a retry.
    extra=[]; acquisition_error=None
    counts=[sum(h['split']==split for h in neg) for split in ('negative_calibration','negative_test')]
    need_cal=need_test=0
    if not a.smoke and a.negative_mode=='budget':
        if a.clean_per_split<max(counts):raise ValueError('clean-per-split must preserve original negatives in budget mode')
        need_cal=a.clean_per_split-counts[0];need_test=a.clean_per_split-counts[1]
    en=coverage_plan(case_plan(neg,[],DET_CASES),DET_CASES)
    en['clean']=[counts[0]+need_cal,counts[1]+need_test]
    planned_neg=sum(sum(v) for v in en.values())
    poscases=('clean','N02','R02') if a.smoke else POS_CASES
    identity={'code':code_hash(),'supplement_sha256':sha(__file__),'selective_sha256':sha(HERE/'reviewer_negatives.py'),'profile_sha256':profile_digest,'key':key_fingerprint(),'mode':'smoke' if a.smoke else a.negative_mode,'cases':list(poscases),'negative_cases':list(DET_CASES),'hosts':[(h['id'],h['pixel_sha256'],h['split']) for h in test+dev+neg],'expected_negative_coverage':en,'payloads':{k:pack(v) for k,v in refs().items()}}
    ip=out/'identity.json';identity=json.loads(json.dumps(identity))
    if ip.exists() and read(ip)!=identity:raise RuntimeError('Output belongs to different inputs/code. Use a separate output directory.')
    dump(ip,identity);dump(profile_snapshot,profile.as_dict())
    calibration=out/'point_calibration.json'
    if calibration.exists():point=Profile(**read(calibration)['profile'])
    else:
        p=Proposal(profile);q=[];logos=list(payloads(ROOT));
        for h in dev:
            x=checked_host(h)
            for _,w in logos:y,_=p.embed(x,w);q.append(psnr(x,y))
        target=float(np.mean(q));point,trials=calibrate_point(profile,dev,[w for _,w in logos],target);dump(calibration,{'proposal_dev_psnr':target,'profile':point.as_dict(),'trials':trials,'scope':'New point control only; no existing matched experiment changed'})
    pos=[]
    # Worker needs only core parameters, not repeated calibration metadata.
    core={**profile.as_dict(),'metadata':{}};point_core={**point.as_dict(),'metadata':{}}
    for h in test:
        for label in refs():
            pos.append((h,label,'proposal',core,poscases))
            if label.startswith('logo'):pos.append((h,label,'point_qim',point_core,poscases))
    def cache_items(kind,tasks):
        result=[]
        for task in tasks:
            p=out/'cache'/kind/(stable(task)+'.json')
            if p.exists():result.append(read(p))
        return result
    if a.stage in ('all','positive'):run_tasks(out,'positive',pos,a.workers)
    if a.stage in ('all','baseline'):
        bp=out/'baseline_status.json'; old=read(bp) if bp.exists() else {}
        if old.get('failed')!=0 or old.get('unit_test_exit_code')!=0 or old.get('records')!=(32 if a.smoke else 128):dump(bp,baseline_checks(manifest,profile,out,1 if a.smoke else 4))
    # Produce independent reports before touching the additional dataset.
    positive=cache_items('positive',pos)
    reports(out,positive,[],en,len(test))
    if need_cal+need_test:
        try:
            extra=selective(manifest,a.data_dir,need_cal,need_test,seed=seed_for('budget-train-negatives',SEED),workers=a.download_workers,annotations=a.annotations,archive=a.train_archive)
            if len(extra)!=need_cal+need_test or len({h['pixel_sha256'] for h in extra})!=len(extra):
                raise RuntimeError('Incomplete or duplicate supplementary dataset')
            from collections import Counter
            if Counter(h['split'] for h in extra)!=Counter({'negative_calibration':need_cal,'negative_test':need_test}):
                raise RuntimeError('Incorrect supplementary split counts')
            if {h['pixel_sha256'] for h in extra}&{h['pixel_sha256'] for h in manifest['hosts']}:
                raise RuntimeError('Supplementary dataset overlaps main manifest')
        except Exception as exc:
            acquisition_error=f'{type(exc).__name__}: {exc}';extra=[]
            print('Additional negative acquisition failed; completing independent studies and existing negatives:',acquisition_error,flush=True)
    negative_plan=case_plan(neg,extra,DET_CASES)
    if not acquisition_error:
        negative_identity={'hosts':[(h['id'],h['sha256'],h['pixel_sha256'],h['split']) for h in extra], 'plan':[(h['id'],list(cases)) for h,cases in negative_plan]}
        nip=out/'negative_identity.json';negative_identity=json.loads(json.dumps(negative_identity))
        if nip.exists() and read(nip)!=negative_identity:raise RuntimeError('Negative cohort changed; use a separate output directory')
        dump(nip,negative_identity)
    dump(out/'negative_acquisition.json',{'status':'failed' if acquisition_error else 'complete','error':acquisition_error,'additional_required':need_cal+need_test,'additional_available':len(extra)})
    dump(out/'supplement_dataset_manifest.json',{'hosts':test+dev+neg+extra,'seed':SEED,'watermarks':manifest['watermarks']})
    dump(out/'negative_plan.json',{'coverage':en,'available_coverage':coverage_plan(negative_plan,DET_CASES),'new_train_hosts':len(extra),'extractions':planned_neg})
    neg_tasks=[(h,core,cases) for h,cases in negative_plan]
    if a.stage in ('all','negative'):run_tasks(out,'negative',neg_tasks[a.shard_index::a.shards],a.workers)
    positive=cache_items('positive',pos);negative=cache_items('negative',neg_tasks)
    cov=reports(out,positive,negative,en,len(test))
    base=read(out/'baseline_status.json') if (out/'baseline_status.json').exists() else {}
    # Keep every failed attempt, including failures before any case row was created.
    dump(out/'failed_tasks.json',[r for r in positive+negative if r['status']!='complete'])
    status={'smoke':a.smoke,'positive_tasks_planned':len(pos),'positive_tasks_complete':sum(r['status']=='complete' for r in positive),'negative_extractions_planned':planned_neg,'negative_acquisition_error':acquisition_error,'negative_extractions_complete':sum(r.get('status')=='complete' for t in negative for r in t.get('cases',[])),'positive_cases_planned':sum(len(c) for _,_,_,_,c in pos),'positive_cases_complete':sum(r.get('status')=='complete' for t in positive for r in t.get('cases',[])),'negative_tasks_planned':len(neg)+need_cal+need_test,'negative_tasks_complete':sum(r['status']=='complete' for r in negative),'negative_coverage':cov,'baseline':base,'guarded_control':'Analytic equivalence to proposal at identical h and period; independent projection check on each embedding, no duplicate ranking','scientific_acceptance_gates':False,'original_results_modified':False}
    status['measurement_complete']=not acquisition_error and status['positive_tasks_complete']==len(pos) and status['negative_tasks_complete']==len(neg)+need_cal+need_test and status['negative_extractions_complete']==planned_neg and bool(base) and base.get('failed')==0 and base.get('unit_test_exit_code')==0 and base.get('records')==(32 if a.smoke else 128)
    dump(out/'status.json',status);print(json.dumps(status,indent=2),flush=True)
    planned=status['positive_cases_planned']+status['negative_extractions_planned']+(32 if smoke else 128)
    complete=status['positive_cases_complete']+status['negative_extractions_complete']+max(0,base.get('records',0)-base.get('failed',0))
    failed=sum(r.get('status')=='failed' for item in positive+negative for r in item.get('cases',[]))+base.get('failed',0)
    # Keep measured coverage literal; an equation-test failure may make the study
    # incomplete even when every image measurement was produced.
    progress(main_out,'reviewer-supplement',planned,complete,failed,started,final=True)
    if not status['measurement_complete']:
        progress_path=main_out/'progress_reviewer-supplement.json'
        record=read(progress_path);record['status']='incomplete';atomic_json(progress_path,record)
    print('Results:',out,flush=True)
    return 0 if status['measurement_complete'] else 2

