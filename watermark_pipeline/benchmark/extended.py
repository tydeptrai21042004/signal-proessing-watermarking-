"""Matched distortion experiments: matched distortion, public-message security, and certificates."""
from pathlib import Path
from copy import deepcopy
import json,time
import numpy as np
import pandas as pd
from .proposal import Proposal, Profile, balanced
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
        p=Profile(**profile.metadata[f'matched_{db}']); p.metadata['measurement_target']='matched'; variants={'proposal':Proposal(p)}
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
        t['matching_tolerance_db']=TOLERANCE
        cases=pd.read_csv(sub/'all_cases.csv'); good=cases[cases.status=='complete'].copy()
        quality=good[['method','host','payload','case','track','clean_psnr','ber']].copy(); quality['target_psnr']=db; quality['psnr_offset']=quality.clean_psnr-db; quality['target_within_tolerance']=abs(quality.psnr_offset)<=TOLERANCE; quality['integer_certified']=good['integer_certified'] if 'integer_certified' in good else None
        measured_points.append(quality)
        ref=good[good.method=='proposal'][['host','payload','case','clean_psnr','ber']].rename(columns={'clean_psnr':'proposal_psnr','ber':'proposal_ber'})
        paired=good.merge(ref,on=['host','payload','case']); paired['psnr_gap']=paired.clean_psnr-paired.proposal_psnr
        eligible=paired[(abs(paired.psnr_gap)<=TOLERANCE)&(abs(paired.clean_psnr-db)<=TOLERANCE)&(abs(paired.proposal_psnr-db)<=TOLERANCE)]
        stats=eligible.groupby(['method','track']).agg(paired_target_cases=('ber','size'),paired_target_ber=('ber','mean'),paired_proposal_ber=('proposal_ber','mean')).reset_index()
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
    return Profile(profile.indices,profile.delta*factor,profile.down*factor,profile.up*factor,deepcopy(profile.metadata))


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
        accepted=[identify(v,threshold,gap_threshold) is not None for v in tm.to_numpy()]
        scores.append(dict(method=mid,track=t,case=c,task='negative_max_reference',threshold=threshold,n=len(test),accept_rate=float(np.mean(test>threshold)),gap_threshold=gap_threshold,identification_negative_n=len(tm),identification_false_accept_rate=float(np.mean(accepted))))
        selected=frame[(frame.status=='complete')&(frame.method==mid)&(frame.track==t)&(frame.case==c)]
        for row in selected.to_dict('records'):
            pred=np.unpackbits(np.frombuffer(bytes.fromhex(row['prediction']),dtype=np.uint8)); sc=np.mean(bank==pred,axis=1); true=names.index(row['payload']); others=np.delete(sc,true)
            chosen=identify(sc,threshold,gap_threshold)
            attacks.append(dict(method=mid,host=row['host'],payload=row['payload'],track=t,case=c,task='identification',status='complete',threshold=threshold,gap_threshold=gap_threshold,score=float(sc[true]),wrong_score=float(others.max()),accepted=int(sc[true]>threshold),wrong_accepted=int(others.max()>threshold),identified=int(chosen==true),wrong_identified=int(chosen is not None and chosen!=true),identification_rejected=int(chosen is None)))
    pd.DataFrame(scores).to_csv(out/'security_negative_max.csv',index=False)
    hosts=stratified_hosts([r for r in manifest['hosts'] if r['split']=='test'],max_hosts or 8)
    m=Proposal(profile)
    # Mismatched public period, same fixed carrier bank. Not a secret key.
    alternate=Proposal(alternate_public_profile(profile)); planned=len(hosts)*5
    completed=0; failed=0
    for h in hosts:

        x=host_image(h['path']); w1,w2=ref['logo1'],ref['logo2']; b1,b2=to_bits(w1),to_bits(w2)
        # Isolate each case so an overwrite failure does not erase other evidence.
        cache={}
        def marked(label):
            if label not in cache: cache[label]=m.embed(x,w1 if label=='logo1' else w2)[0]
            return cache[label]
        def make_case(label):
            if label=='public_unauthorized_embedding': return marked('logo2'),m
            if label=='overwrite': return m.embed(marked('logo1'),w2)[0],m
            if label=='repeat_same': return m.embed(marked('logo1'),w1)[0],m
            if label=='two_copy_collusion': return np.rint((marked('logo1').astype(float)+marked('logo2'))/2).astype(np.uint8),m
            return marked('logo1'),alternate
        try: marked('logo1')
        except Exception: pass  # independent case rows below retain failures
        threshold=thresholds.get(('proposal','clean','clean'),float('inf'))
        for label in ('public_unauthorized_embedding','overwrite','repeat_same','two_copy_collusion','wrong_public_profile'):
            row=dict(method='proposal',host=h['id'],payload='logo1/logo2',track='security',case=label,task=label,status='failed')
            try:
                img,detector=make_case(label); pred=to_bits(detector.extract(img))
                s1=float(np.mean(pred==b1)); s2=float(np.mean(pred==b2))
                row.update(status='complete',threshold=threshold,score=s1,wrong_score=s2,accepted=int(s1>threshold),wrong_accepted=int(s2>threshold),identified=None,psnr_host=psnr(x,img),psnr_marked=psnr(cache['logo1'],img) if 'logo1' in cache else None,threshold_resolvable=bool(np.isfinite(threshold)),threshold_scope='original_public_profile; descriptive only for mismatched profile')
                completed+=1
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}'; failed+=1
            attacks.append(row)
    a=pd.DataFrame(attacks); a.to_csv(out/'security_cases.csv',index=False)
    if not a.empty and {'score','wrong_score','accepted','wrong_accepted','identified'}.issubset(a.columns): a[a.get('status',pd.Series(index=a.index,dtype=object))!='failed'].groupby(['method','track','case','task'])[[c for c in ('score','wrong_score','accepted','wrong_accepted','identified','wrong_identified','identification_rejected') if c in a.columns]].mean().reset_index().to_csv(out/'security_summary.csv',index=False)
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
    energy_columns=['host','payload','initial_projection_scope','initial_fixed_reference_sse','initial_joint_reference_sse','initial_projection_energy_saved','initial_projection_saving_ratio','pre_consensus_rgb_sse','final_rgb_sse']
    clean.reindex(columns=energy_columns).to_csv(out/'projection_energy.csv',index=False)
    atomic_json(out/'math_certificate.json',{'bound_violations':int(p.bound_violation.sum()),'relaxed_clean_fallbacks':int(clean['relaxed_fallback'].fillna(False).sum()) if 'relaxed_fallback' in clean else 0,'integer_certified_fraction':float(clean['integer_certified'].mean()) if len(clean) and 'integer_certified' in clean else None,'clean_exact_fraction':float(clean.clean_feasible.mean()) if len(clean) else None,'rgb_feasible_fraction':float(clean.distortion_feasible.mean()) if len(clean) else None,'continuous_feasible_fraction':float(clean.continuous_feasible.mean()) if len(clean) else None,'failed_proposal_cases':int(((df.method=='proposal')&(df.status!='complete')).sum()),'mean_integrated_vulnerability':float(clean.integrated_vulnerability.mean()) if len(clean) else None,'mean_geometric_margin':float(clean.geometric_mean_margin.mean()) if len(clean) else None,'scope':'Conditional conic projection, bounded integer-budget repair and (if enabled) encoder-only channel-consensus refinement; realized_integer_spectrum rows report realized achromatic energy, not an ideal-target projection cost; actual RGB budget and clean decoding audited; no global integer or actual BER optimality'})
    progress(out,'mathematics',len(p),len(p),0,time.monotonic(),final=True)
