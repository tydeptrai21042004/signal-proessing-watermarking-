"""Matched distortion experiments: matched distortion, public-message security, and certificates."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .proposal import Proposal, Profile, balanced
from .qim import QIM
from .runner import Store, run, stable, methods
from .data import host_image,payloads
from .fast_runtime import stratified_hosts, atomic_json, progress, deadline_reached, SENSITIVITY_IDS
from .detection import calibrate_threshold
from watermark_pipeline.shared.metrics import psnr, to_bits, ber
from .attacks import normal60, apply_normal
from .workflows import Engine, operational24


def matched(root,manifest,profile,out,seed,workers,max_hosts=None,case_limit=None):
    """All methods at development-frozen operating points. Export actual
    paired test fidelity gaps; no unsupported point is called matched."""
    from .runner import make_baseline
    from .baseline_calibration import TARGETS,TOLERANCE
    out=Path(out); configs=[]; tables=[]; completed=[]; start=time.monotonic()
    selected=profile.metadata['baseline_operating_points']
    for db in TARGETS:
        p=Profile(**profile.metadata[f'matched_{db}']); variants={'proposal':Proposal(p)}
        for mid,r in selected[str(db)].items():
            configs.append({'target_psnr':db,'method':mid,**r})
            # Include closest achievable point for transparency, even if
            # unsupported at the requested target. Mark explicitly below.
            variants[mid]=make_baseline(mid,r['parameters'])
        pd.DataFrame(configs).to_csv(out/'matched_calibration.csv',index=False)
        sub=out/f'matched_{db}'; store=run(root,manifest,p,sub,list(variants),'all',seed,max_hosts,case_limit,variants,workers,SENSITIVITY_IDS)
        store.db.close(); cov=json.loads((sub/'progress_all.json').read_text()); completed.append(cov)
        file=sub/'summary.csv'
        if not file.exists(): continue
        t=pd.read_csv(file); t['target_psnr']=db; t['psnr_offset']=t.clean_psnr-db
        t['development_supported']=t.method.map({m:r['supported_on_development'] for m,r in selected[str(db)].items()}).fillna(True)
        t['target_within_tolerance']=abs(t.psnr_offset)<=TOLERANCE
        cases=pd.read_csv(sub/'all_cases.csv'); good=cases[cases.status=='complete']; ref=good[good.method=='proposal'][['host','payload','case','clean_psnr','ber']].rename(columns={'clean_psnr':'proposal_psnr','ber':'proposal_ber'})
        paired=good.merge(ref,on=['host','payload','case']); paired['psnr_gap']=paired.clean_psnr-paired.proposal_psnr
        eligible=paired[(abs(paired.psnr_gap)<=TOLERANCE)&(abs(paired.clean_psnr-db)<=TOLERANCE)&(abs(paired.proposal_psnr-db)<=TOLERANCE)]
        stats=eligible.groupby(['method','track']).agg(paired_target_cases=('ber','size'),paired_target_ber=('ber','mean'),paired_proposal_ber=('proposal_ber','mean')).reset_index()
        t=t.merge(stats,on=['method','track'],how='left'); t['paired_target_cases']=t.paired_target_cases.fillna(0).astype(int); tables.append(t)
    if tables: pd.concat(tables,ignore_index=True).to_csv(out/'distortion_matched.csv',index=False)
    progress(out,'matched',sum(x['planned'] for x in completed),sum(x['complete'] for x in completed),sum(x['failed'] for x in completed),start,final=True)

def security(root,manifest,profile,out,seed,max_hosts=None):
    """Local threat tests only; public embedding is not authentication.
    Max-reference threshold calibrated on independent negative hosts. Scores are
    grouped by host, and identification uses only the declared reference bank.
    """
    out=Path(out); start=time.monotonic(); store=Store(out); frame=store.frame(); store.db.close()
    required={'status','method','track','case','payload','prediction'}
    if frame.empty or not required.issubset(frame.columns) or not (frame['status']=='complete').any():
        raise RuntimeError('Security requires completed main benchmark cases; run normal and operational first')
    det_progress=json.loads((out/'progress_detection.json').read_text())
    if det_progress['status']!='complete': raise RuntimeError('Security thresholds require completed negative calibration/test')
    neg=pd.read_csv(out/'negative_scores.csv',usecols=['method','split','host','track','case','reference','score','status'])
    ref=dict(payloads(root,'bundled_reference',seed)); ref.update(random1=balanced(seed),random2=balanced(seed+1))
    names=list(ref); bank=np.stack([to_bits(ref[k]) for k in names]); scores=[]; attacks=[]
    public=neg.method.unique()
    thresholds={}
    for (mid,t,c),g in neg[neg.status=='complete'].groupby(['method','track','case']):
        cal=g[g.split=='negative_calibration'].groupby('host').score.max(); test=g[g.split=='negative_test'].groupby('host').score.max()
        if not len(cal) or not len(test): continue
        threshold=calibrate_threshold(cal,.01); thresholds[(mid,t,c)]=threshold
        scores.append(dict(method=mid,track=t,case=c,task='negative_max_reference',threshold=threshold,n=len(test),accept_rate=float(np.mean(test>threshold))))
        selected=frame[(frame.status=='complete')&(frame.method==mid)&(frame.track==t)&(frame.case==c)]
        for row in selected.to_dict('records'):
            pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); sc=np.mean(bank==pred,axis=1); k=int(np.argmax(sc)); true=names.index(row['payload']); others=np.delete(sc,true)
            attacks.append(dict(method=mid,host=row['host'],payload=row['payload'],track=t,case=c,task='identification',threshold=threshold,score=float(sc[true]),wrong_score=float(others.max()),accepted=int(sc[true]>threshold),wrong_accepted=int(others.max()>threshold),identified=int(k==true and sc[k]>threshold and np.sum(sc==sc[k])==1)))
    pd.DataFrame(scores).to_csv(out/'security_negative_max.csv',index=False)
    hosts=stratified_hosts([r for r in manifest['hosts'] if r['split']=='test'],max_hosts or 8)
    m=Proposal(profile)
    # Independent public assignment of the SAME method, no historical detector.
    perm=np.random.default_rng(seed+97531).permutation(len(profile.indices))
    alternate=Proposal(Profile(profile.indices[perm],profile.delta[perm],profile.down[perm],profile.up[perm],dict(profile.metadata))); planned=len(hosts)*5
    completed=0; failed=0
    for h in hosts:
        if deadline_reached(): break
        x=host_image(h['path']); w1,w2=ref['random1'],ref['random2']; b1,b2=to_bits(w1),to_bits(w2)
        try:
            y1,_=m.embed(x,w1); y2,_=m.embed(x,w2); overwrite,_=m.embed(y1,w2); repeated,_=m.embed(y1,w1)
        except Exception as exc:
            for label in ('public_unauthorized_embedding','overwrite','repeat_same','two_copy_collusion','wrong_public_profile'):
                attacks.append(dict(method='proposal',host=h['id'],payload='random1/random2',track='security',case=label,task=label,status='failed',error=f'{type(exc).__name__}: {exc}'))
            failed+=5; continue
        collusion=np.rint((y1.astype(float)+y2)/2).astype(np.uint8)
        threshold=thresholds.get(('proposal','clean','clean'),float('inf'))
        # Re-embedding by an independent party is a direct forgery construction
        # for a public embedder, not a cryptographic authentication guarantee.
        cases=[('public_unauthorized_embedding',y2,m),('overwrite',overwrite,m),('repeat_same',repeated,m),('two_copy_collusion',collusion,m),('wrong_public_profile',y1,alternate)]
        for label,img,detector in cases:
            pred=to_bits(detector.extract(img)); s1=float(np.mean(pred==b1)); s2=float(np.mean(pred==b2)); attacks.append(dict(method='proposal',host=h['id'],payload='random1/random2',track='security',case=label,task=label,status='complete',threshold=threshold,score=s1,wrong_score=s2,accepted=int(s1>threshold),wrong_accepted=int(s2>threshold),identified=None,psnr_host=psnr(x,img),psnr_marked=psnr(y1,img),threshold_resolvable=bool(np.isfinite(threshold)),threshold_scope='original_public_profile; descriptive only for mismatched profile'))
            completed+=1
    a=pd.DataFrame(attacks); a.to_csv(out/'security_cases.csv',index=False)
    if not a.empty and {'score','wrong_score','accepted','wrong_accepted','identified'}.issubset(a.columns): a[a.get('status',pd.Series(index=a.index,dtype=object))!='failed'].groupby(['method','track','case','task'])[['score','wrong_score','accepted','wrong_accepted','identified']].mean().reset_index().to_csv(out/'security_summary.csv',index=False)
    progress(out,'security',planned,completed,failed,start,final=True)


def math_validation(root,manifest,profile,out,seed):
    """Measured certificate audit; no synthetic claims of experimental success."""
    out=Path(out); store=Store(out); df=store.frame(); store.db.close()
    if df.empty or not {'method','status'}.issubset(df.columns):
        raise RuntimeError('Mathematical validation requires completed main benchmark cases; run normal and operational first')
    p=df[(df.method=='proposal')&(df.status=='complete')].copy()
    if p.empty: raise ValueError('No completed proposal cases')
    p['bound_violation']=(p.ber>np.minimum(p.ber_bound,p.log_ber_bound)+1e-12).astype(int)
    p['bound_slack']=p.ber_bound-p.ber
    p.groupby('track')[['ber','ber_bound','uniform_ber_bound','log_ber_bound','integrated_vulnerability','geometric_mean_margin','bound_slack','bound_violation','clean_feasible','distortion_feasible','ideal_spectral_sse','actual_clean_rgb_sse','synthesis_coordinate_sse','continuous_feasible','realized_min_margin']].agg(['mean','max','sum']).to_csv(out/'mathematical_validation.csv')
    pd.DataFrame(profile.metadata.get('calibration_candidates',[])).to_json(out/'calibration_candidates.json',orient='records',indent=2)
    pd.DataFrame(profile.metadata.get('control_calibration_candidates',[])).to_json(out/'control_calibration_candidates.json',orient='records',indent=2)
    clean=p[p.track=='clean']
    atomic_json(out/'math_certificate.json',{'bound_violations':int(p.bound_violation.sum()),'relaxed_clean_fallbacks':int(clean['relaxed_fallback'].fillna(False).sum()) if 'relaxed_fallback' in clean else 0,'integer_certified_fraction':float(clean['integer_certified'].mean()) if len(clean) and 'integer_certified' in clean else None,'clean_exact_fraction':float(clean.clean_feasible.mean()) if len(clean) else None,'rgb_feasible_fraction':float(clean.distortion_feasible.mean()) if len(clean) else None,'continuous_feasible_fraction':float(clean.continuous_feasible.mean()) if len(clean) else None,'failed_proposal_cases':int(((df.method=='proposal')&(df.status!='complete')).sum()),'mean_integrated_vulnerability':float(clean.integrated_vulnerability.mean()) if len(clean) else None,'mean_geometric_margin':float(clean.geometric_mean_margin.mean()) if len(clean) else None,'scope':'Conditional conic projection and bounded integer-budget repair; spectral energy in joint-refinement rows is realized achromatic energy (see spectral_energy_kind), not an ideal-target projection cost; actual RGB budget audited; no global integer or actual BER optimality'})
    progress(out,'mathematics',len(p),len(p),0,time.monotonic(),final=True)
