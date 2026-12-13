"""Matched distortion experiments: matched distortion, public-message security, and certificates."""
from pathlib import Path
from copy import deepcopy
import json,time
import numpy as np
import pandas as pd
from .active_proposal import Proposal, Profile, benchmark_nonce, research_key
from .qim import QIM
from .runner import Store, run, stable, methods
from .data import host_image,payloads
from .fast_runtime import stratified_hosts, atomic_json, progress, SENSITIVITY_IDS
from .detection import calibrate_threshold, identify
from watermark_pipeline.shared.metrics import psnr, to_bits, ber
from .attacks import normal60, apply_normal
from .workflows import Engine, operational24


def matched(root,manifest,profile,out,seed,workers,max_hosts=None,case_limit=None):
    """All methods at development-frozen operating points. Export actual
    paired test fidelity gaps; no unsupported point is called matched."""
    from .runner import make_baseline
    from .baseline_calibration import TARGETS,TOLERANCE
    out=Path(out); configs=[]; tables=[]; measured_points=[]; completed=[]; start=time.monotonic()
    selected=profile.metadata['baseline_operating_points']
    for db in TARGETS:
        pr=profile.metadata['proposal_operating_points'][str(db)]
        p=profile.modified(period=pr['period']); p.metadata['measurement_target']=f'matched_{db}'; p.metadata['baseline_parameters']={mid:r['parameters'] for mid,r in selected[str(db)].items()}; variants={'proposal':Proposal(p)}
        configs.append({'target_psnr':db,'method':'proposal',**pr})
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
        t['development_supported']=t.method.map({'proposal':pr['quality_supported'],**{m:r['quality_supported'] for m,r in selected[str(db)].items()}}).fillna(False)
        t['dev_mean_psnr']=t.method.map({'proposal':pr['dev_psnr'],**{m:r['dev_psnr'] for m,r in selected[str(db)].items()}})
        t['test_mean_within_tolerance']=abs(t.psnr_offset)<=TOLERANCE
        t['target_within_tolerance']=t['development_supported']
        t['matching_tolerance_db']=TOLERANCE
        cases=pd.read_csv(sub/'all_cases.csv'); good=cases[cases.status=='complete'].copy()
        quality=good[['method','host','payload','case','track','clean_psnr','ber','nc','ncc','attack_input_sha256','attack_output_sha256','profile_id']].copy(); quality['target_psnr']=db; quality['psnr_offset']=quality.clean_psnr-db; quality['target_within_tolerance']=abs(quality.psnr_offset)<=TOLERANCE; quality['integer_certified']=good['integer_certified'] if 'integer_certified' in good else None
        quality['development_supported']=quality.method.map({'proposal':pr['quality_supported'],**{m:r['quality_supported'] for m,r in selected[str(db)].items()}}); measured_points.append(quality)
        ref=good[good.method=='proposal'][['host','payload','case','clean_psnr','ber','nc','ncc']].rename(columns={'clean_psnr':'proposal_psnr','ber':'proposal_ber','nc':'proposal_nc','ncc':'proposal_ncc'})
        paired=good.merge(ref,on=['host','payload','case']); paired['psnr_gap']=paired.clean_psnr-paired.proposal_psnr
        eligible=paired[(abs(paired.psnr_gap)<=TOLERANCE)&(abs(paired.clean_psnr-db)<=TOLERANCE)&(abs(paired.proposal_psnr-db)<=TOLERANCE)]
        stats=eligible.groupby(['method','track']).agg(paired_target_cases=('ber','size'),paired_target_ber=('ber','mean'),paired_proposal_ber=('proposal_ber','mean'),paired_target_nc=('nc','mean'),paired_proposal_nc=('proposal_nc','mean'),paired_target_ncc=('ncc','mean'),paired_proposal_ncc=('proposal_ncc','mean')).reset_index()
        t=t.merge(stats,on=['method','track'],how='left'); t['paired_target_cases']=t.paired_target_cases.fillna(0).astype(int); tables.append(t)
    if measured_points:
        pd.concat(measured_points,ignore_index=True).to_csv(out/'matched_case_quality.csv',index=False)
    if tables:
        all_points=pd.concat(tables,ignore_index=True)
        all_points.to_csv(out/'distortion_matched.csv',index=False)
        all_points.to_csv(out/'robustness_distortion_points.csv',index=False)
    progress(out,'matched',sum(x['planned'] for x in completed),sum(x['complete'] for x in completed),sum(x['failed'] for x in completed),start,final=True)

def alternate_public_profile(profile):
    factor=1.25
    return profile.modified(period=[v*factor for v in profile.core.period])


def security(root,manifest,profile,out,seed,max_hosts=None):
    """Local keyed threat tests only; watermark identification is not authentication.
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
    ref=dict(payloads(root,'bundled_reference',seed))
    names=list(ref); bank=np.stack([to_bits(ref[k]) for k in names]); scores=[]; attacks=[]
    thresholds={}
    for (mid,t,c),g in neg[neg.status=='complete'].groupby(['method','track','case']):
        cal=g[g.split=='negative_calibration'].groupby('host').score.max(); test=g[g.split=='negative_test'].groupby('host').score.max()
        if not len(cal) or not len(test): continue
        threshold=calibrate_threshold(cal,.01); thresholds[(mid,t,c)]=threshold
        # Independent negative calibration for closed-set rejection, not authentication.
        def score_matrix(split):
            return g[g.split==split].pivot_table(index='host',columns='reference',values='score',aggfunc='max').reindex(columns=names).dropna()
        cm=score_matrix('negative_calibration'); tm=score_matrix('negative_test')
        if cm.empty or tm.empty: continue
        ordered=np.sort(cm.to_numpy(),axis=1); gaps=ordered[:,-1]-ordered[:,-2]
        gap_threshold=calibrate_threshold(gaps,.05)
        if mid=='proposal': threshold=max(.63,threshold);gap_threshold=max(.04,gap_threshold)
        accepted=[identify(v,threshold,gap_threshold) is not None for v in tm.to_numpy()]
        scores.append(dict(method=mid,track=t,case=c,task='negative_max_reference',threshold=threshold,n=len(test),accept_rate=float(np.mean(test>threshold)),gap_threshold=gap_threshold,identification_negative_n=len(tm),identification_false_accept_rate=float(np.mean(accepted))))
        selected=frame[(frame.status=='complete')&(frame.method==mid)&(frame.track==t)&(frame.case==c)]
        for row in selected.to_dict('records'):
            pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); sc=np.mean(bank==pred,axis=1); true=names.index(row['payload']); others=np.delete(sc,true)
            chosen=identify(sc,threshold,gap_threshold)
            attacks.append(dict(method=mid,host=row['host'],payload=row['payload'],track=t,case=c,task='identification',status='complete',threshold=threshold,gap_threshold=gap_threshold,score=float(sc[true]),wrong_score=float(others.max()),accepted=int(chosen==true),wrong_accepted=int(chosen is not None and chosen!=true),raw_reference_threshold_pass=int(sc[true]>threshold),raw_wrong_reference_threshold_pass=int(others.max()>threshold),identified=int(chosen==true),wrong_identified=int(chosen is not None and chosen!=true),identification_rejected=int(chosen is None)))
    pd.DataFrame(scores).to_csv(out/'security_negative_max.csv',index=False)
    hosts=stratified_hosts([r for r in manifest['hosts'] if r['split']=='test'],max_hosts or 8)
    m=Proposal(profile)
    # Mismatched public period, same fixed carrier bank. Not a secret key.
    import hashlib
    wrong=Proposal(profile,secret=hashlib.sha256(research_key()+b'wrong-key-control').digest()); public=Proposal(profile.modified(keyed=False)); planned=len(hosts)*5
    completed=0; failed=0
    for h in hosts:

        x=host_image(h['path']); w1,w2=ref['logo1'],ref['logo2']; b1,b2=to_bits(w1),to_bits(w2)
        # Isolate each case so an overwrite failure does not erase other evidence.
        y1,nonce=m.embed(x,w1); y2,other_nonce=m.embed(x,w2)
        # Claim the same declared nonce throughout a security comparison.
        # Cross-asset replay and public/wrong-key re-embedding are distinct.
        scenarios={
            'public_forgery':(public.embed(x,w2,nonce=nonce)[0],m),
            'wrong_key':(y1,wrong),
            'wrong_key_overwrite':(wrong.embed(y1,w2,nonce=nonce)[0],m),
            'two_copy_collusion':(np.rint((y1.astype(float)+y2)/2).astype(np.uint8),m),
            'cross_asset_replay':(y2,m),
        }
        threshold=max(.63,float(thresholds.get(('proposal','clean','clean'),.63)))
        gap_threshold=.04
        for label,(img,detector) in scenarios.items():
            row=dict(method='proposal',host=h['id'],payload='logo1/logo2',track='security',case=label,task=label,status='failed',asset_nonce=nonce.hex(),receiver_scope='same complete bounded canonical receiver')
            try:
                pred=to_bits(detector.extract(img,nonce));sc=np.mean(bank==pred,axis=1);chosen=identify(sc,threshold,gap_threshold)
                row.update(status='complete',threshold=threshold,gap_threshold=gap_threshold,score=float(sc[0]),wrong_score=float(sc[1]),accepted=int(chosen==0),wrong_accepted=int(chosen==1),identified=chosen,identification_rejected=int(chosen is None),psnr_host=psnr(x,img),psnr_marked=psnr(y1,img),threshold_scope='max of negative-calibrated threshold and frozen pilot floor; report TPR separately')
                completed+=1
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}';failed+=1
            attacks.append(row)
    a=pd.DataFrame(attacks); a.to_csv(out/'security_cases.csv',index=False)
    if not a.empty and {'score','wrong_score','accepted','wrong_accepted','identified'}.issubset(a.columns): a[a.get('status',pd.Series(index=a.index,dtype=object))!='failed'].groupby(['method','track','case','task'])[[c for c in ('score','wrong_score','accepted','wrong_accepted','identified','wrong_identified','identification_rejected') if c in a.columns]].mean().reset_index().to_csv(out/'security_summary.csv',index=False)
    progress(out,'security',planned,completed,failed,start,final=True)


def math_validation(root,manifest,profile,out,seed):
    out=Path(out); start=time.monotonic(); store=Store(out); df=store.frame(); store.db.close()
    if df.empty or not {'method','status'}.issubset(df.columns): raise RuntimeError('Mathematical validation requires completed main benchmark cases')
    p=df[(df.method=='proposal')&(df.status=='complete')].copy(); clean=p[p.track=='clean'].copy()
    if clean.empty: raise ValueError('No completed clean proposal cases')
    cols=['host','payload','rgb_sse','realized_target_coordinate_rmse','safe_set_violation_count','min_identity_margin','ber','clean_errors_identity','registration_alignment','registration_coverage']
    clean.reindex(columns=cols).to_csv(out/'projection_energy.csv',index=False)
    p.groupby('track')[['ber','clean_psnr','registration_coverage','safe_set_violation_count','realized_target_coordinate_rmse']].agg(['mean','max','sum']).to_csv(out/'mathematical_validation.csv')
    atomic_json(out/'math_certificate.json',{'clean_pairs':len(clean),'clean_exact_fraction':float((clean.ber==0).mean()),'safe_set_violations':int(clean.safe_set_violation_count.sum()),'fixed_sum_allocator_exact':None,'continuous_minimum_energy_projection':True,'global_joint_optimum_certified':False,'failed_proposal_cases':int(((df.method=='proposal')&(df.status!='complete')).sum()),'scope':'Continuous minimum-energy RGB projection, rounded/clipped three-pass realization; measured safe-set membership. No integer optimality claim.'})
    progress(out,'mathematics',len(p),len(p),0,start,final=True)
