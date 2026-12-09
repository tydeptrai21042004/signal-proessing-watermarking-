"""Supplementary experiments for one PSSP proposal. No second headline method.
All order controls and synthetic channel checks are separately labelled. Reports
are descriptive on successful matched cases, with missing/failure counts.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .fast_runtime import atomic_json,progress,stratified_hosts,deadline_reached,FAST_METHODS
from .data import host_image
from .proposal import Proposal,Profile,scales,parity,_REFS,_REF_GROUP,ROOT3
from .runner import run,conditions,access

METRICS=('nc','ber','ncc')
KEY=['host','payload','track','case','seed']

def order_experiment(root,manifest,profile,out,seed,workers,max_hosts):
    """Same fixed images/payloads, A→B, B→A, A and B; no diagnostic headline score."""
    out=Path(out); start=time.monotonic(); sub=out/'order_effects'
    if not profile.metadata.get('channel_consensus'):
        raise ValueError('Order experiment expects the unified consensus proposal')
    control=Profile(**profile.as_dict()); control.metadata['channel_consensus']=False
    variants={'proposal':Proposal(profile),'A08_consensus_disabled':Proposal(control)}
    store=run(root,manifest,profile,sub,list(variants),'diagnostics',seed,max_hosts,None,variants,workers)
    frame=store.frame(); store.db.close(); cov=json.loads((sub/'progress_diagnostics.json').read_text())
    rows=[]
    for (mid,host,payload),g in frame.groupby(['method','host','payload']):
        g=g[g.status=='complete'].set_index('case')
        for i in range(1,4):
            ids=[f'D{i}{s}' for s in ('a','b','s1','s2')]
            if not set(ids)<=set(g.index):continue
            r={'method':mid,'host':host,'payload':payload,'pair':i}
            for metric in METRICS:
                a,b,x,y=(float(g.loc[k,metric]) for k in ids)
                r.update({f'{metric}_AB':a,f'{metric}_BA':b,f'{metric}_A':x,f'{metric}_B':y,f'{metric}_signed_order_effect':a-b,f'{metric}_absolute_order_effect':abs(a-b),f'{metric}_AB_minus_worst_isolated':a-(max(x,y) if metric=='ber' else min(x,y)),f'{metric}_BA_minus_worst_isolated':b-(max(x,y) if metric=='ber' else min(x,y))})
            rows.append(r)
    pd.DataFrame(rows).to_csv(out/'reviewer_order_effects.csv',index=False)
    expected_triplets=cov['planned']//len(conditions('diagnostics'))*3
    atomic_json(out/'reviewer_order_coverage.json',{'planned_groups':expected_triplets,'complete_groups':len(rows),'case_coverage':cov,'interpretation':'Supplementary within-pair order effects, not a third headline robustness track. Controls are ablations only.'})
    progress(out,'order-effects',cov['planned'],cov['complete'],cov['failed'],start,final=True)


def mechanism_experiment(manifest,profile,out,max_hosts):
    """Numerical check of exact cancellation for blockwise circular real filters.
    Test actual host fields, not synthetic watermark robustness. Nonuniform gains
    illustrate the boundary of the theorem and are not expected to be invariant.
    """
    from .local_fourier import order,NC,NB,IDS
    out=Path(out);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if profile.metadata.get('spectral_basis')!='mode_local16' or profile.metadata.get('chart')!='bandwise':
        raise ValueError('Mechanism experiment requires mode-homogeneous chart')
    model=Proposal(profile); hosts=stratified_hosts([h for h in manifest['hosts'] if h['split']=='test'],max_hosts)
    bank=np.r_[profile.indices,_REFS]; groups=np.r_[profile._band_groups,_REF_GROUP]
    packed=order()[bank[:,0]*256+bank[:,1]-1]; modes=packed%NC
    if np.any(packed>=NB*NC) or any(len(np.unique(modes[groups==k]))!=1 for k in range(8)):
        raise AssertionError('Carrier/reference mode homogeneity failed')
    rng=np.random.default_rng(7821); rows=[]
    for h in hosts:
        if deadline_reached():break
        field=host_image(h['path']).astype(np.float64).sum(2)/ROOT3
        s=model.forward(field); z=abs(s[profile._index_tuple])/scales(s,profile)
        for kind in ('common_mode_gain','spatially_varying_gain'):
            for rep in range(3):
                gain=rng.uniform(.5,1.5,NC); raw=np.ones(NB*128); raw[:NB*NC]=np.tile(gain,NB)
                if kind=='spatially_varying_gain': raw[:NB*NC]*=np.repeat(rng.uniform(.7,1.3,NB),NC)
                scaled=s.copy(); scaled[:,1:]*=raw[order()].reshape(512,256)
                observed=model.forward(model.inverse(scaled)); zz=abs(observed[profile._index_tuple])/scales(observed,profile)
                error=np.abs(zz-z); relative=float(np.max(error/np.maximum(1.,np.abs(z))))
                r={'host':h['id'],'channel':kind,'repeat':rep,'relative_max_coordinate_error':relative,'mean_abs_coordinate_error':float(error.mean()),'parity_disagreement_fraction':float(np.mean(parity(z,profile.delta)!=parity(zz,profile.delta))),'expected_invariance':kind=='common_mode_gain','status':'complete'}
                if kind=='common_mode_gain' and relative>1e-9:r['status']='failed'
                rows.append(r)
    frame=pd.DataFrame(rows);frame.to_csv(out/'mechanism_cases.csv',index=False)
    good=frame[frame.status=='complete'] if len(frame) else frame
    results=[]
    if len(frame):
        results=frame.groupby('channel').agg(cases=('status','size'),max_relative_error=('relative_max_coordinate_error','max'),mean_parity_disagreement=('parity_disagreement_fraction','mean')).reset_index().to_dict('records')
    atomic_json(out/'mechanism_summary.json',{'planned':6*len(hosts),'complete':len(good),'failed':len(frame)-len(good),'channels':results,'scope':'Float orthogonal analysis, shared nonzero frequency gains and spatially varying gains. Not RGB quantization, JPEG or real geometric invariance; not a watermark recovery benchmark.'})
    progress(out,'mechanism',6*len(hosts),len(good),len(frame)-len(good),start,final=True)


def paired_metrics(frame,reference='proposal',comparators=None):
    """Host-cluster paired estimates; do not infer equivalence from overlapping CIs."""
    rows=[];rng=np.random.default_rng(42)
    if frame.empty:return pd.DataFrame()
    if frame.duplicated(KEY+['method']).any():raise ValueError('Duplicate method identities in paired statistics')
    for track,g in frame[frame.track.isin(['normal','operational'])].groupby('track'):
        ref=g[g.method==reference]
        for mid in comparators if comparators is not None else sorted(set(g.method)-{reference}):
            other=g[g.method==mid];pair=ref.merge(other,on=KEY,suffixes=('_proposal','_control'),how='outer',indicator=True)
            complete=pair[(pair._merge=='both')&(pair.status_proposal=='complete')&(pair.status_control=='complete')]
            for metric in METRICS:
                a,b=f'{metric}_proposal',f'{metric}_control'
                if a not in pair or b not in pair:continue
                d=complete.dropna(subset=[a,b]);diff=(d[a]-d[b]).groupby(d.host).mean()
                # A separate failure-as-worst sensitivity analysis, only on both attempted rows.
                both=pair[pair._merge=='both']; worst=1. if metric=='ber' else (-1. if metric=='ncc' else 0.)
                w1=both[a].where(both.status_proposal=='complete',worst);w2=both[b].where(both.status_control=='complete',worst)
                boot=rng.choice(diff.to_numpy(),(2000,len(diff)),replace=True).mean(1) if len(diff) else np.array([np.nan])
                rows.append({'reference':reference,'comparator':mid,'access':access(mid),'same_access':access(mid)==access(reference),'track':track,'metric':metric,'union_observed_cases':len(pair),'both_attempted_cases':len(both),'complete_matched_cases':len(d),'hosts':len(diff),'mean_host_difference':diff.mean(),'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975)),'failure_as_worst_case_difference':float((w1-w2).mean()),'scope':'Descriptive host bootstrap; missing/unattempted cases are not imputed.'})
    return pd.DataFrame(rows)


def reviewer_analysis(out,frame):
    out=Path(out); main=frame[frame.method.isin(FAST_METHODS)&frame.track.isin(['clean','normal','operational'])].copy()
    paired_metrics(main).to_csv(out/'reviewer_paired_metrics.csv',index=False)
    good=main[main.status=='complete']; summaries=[]
    for strat in ('dataset','payload','family','calibration_seen'):
        if strat not in main:continue
        keys=['method','access','track',strat]; a=main.groupby(keys,dropna=False).status.agg(attempted='size',complete=lambda x:(x=='complete').sum()).reset_index()
        b=good.groupby(keys,dropna=False)[list(METRICS)].mean().reset_index()
        s=a.merge(b,on=keys,how='left').rename(columns={strat:'stratum'}); s['stratum_type']=strat;summaries.append(s)
    if summaries:pd.concat(summaries,ignore_index=True).to_csv(out/'reviewer_strata.csv',index=False)
    # Matched access classes only; no pooled ranking across distinct information requirements.
    ranks=[]
    for (cls,track),g in good.groupby(['access','track']):
        members=[m for m in FAST_METHODS if access(m)==cls]; piv=g.pivot(index=KEY,columns='method',values='nc').reindex(columns=members).dropna()
        for rank,(mid,val) in enumerate(piv.mean().sort_values(ascending=False).items(),1):
            if len(piv):ranks.append({'access':cls,'track':track,'method':mid,'matched_cases':len(piv),'nc':val,'rank_within_access':rank})
    pd.DataFrame(ranks).to_csv(out/'reviewer_access_summary.csv',index=False)
    path=out/'journey_stages.csv'
    if path.exists() and path.stat().st_size>1:
        stages=pd.read_csv(path);cols=[c for c in (*METRICS,'journey_abs_mean','guard_violation','realized_min_margin') if c in stages]
        if cols:stages.groupby(['method','case','stage','operation'])[cols].agg(['mean','count']).to_csv(out/'reviewer_stage_metrics.csv')
    path=out/'ablation/all_cases.csv'
    if path.exists():
        a=pd.read_csv(path,low_memory=False);paired_metrics(a,comparators=['A08_consensus_disabled']).to_csv(out/'reviewer_consensus_ablation.csv',index=False)
    det=[]
    for folder in (out,out/'low_fpr'):
        p=folder/'detection_results.csv'
        if not p.exists() or p.stat().st_size<=1:continue
        d=pd.read_csv(p); d['scope']=folder.name; d['empirical_target_supported']=d.target_resolvable.astype(str).str.lower().eq('true') & d.ci_upper_below_target.astype(str).str.lower().eq('true'); det.append(d)
    if det:pd.concat(det,ignore_index=True).to_csv(out/'reviewer_detection_audit.csv',index=False)
    atomic_json(out/'reviewer_analysis_scope.json',{'primary_methods':FAST_METHODS,'headline_tracks':['clean','normal','operational'],'supplementary_only':['order-effects','mechanism','ablation','hyperparameters','matched','detection','security','runtime'],'warning':'No cross-access rank claim. Paired statistics are conditional on matched complete cases; see coverage and failures. Bootstrap intervals are descriptive and not multiplicity adjusted.'})


def source_parameter_experiment(root,manifest,profile,out,seed,workers,max_hosts=3,condition_ids=None):
    """Separate common-input comparison at declared source/adapter defaults.
    This does not assert original-paper equivalence or replace calibrated main results.
    """
    from .runner import make_baseline
    out=Path(out);start=time.monotonic(); sub=out/'source_parameters'
    variants={'proposal':Proposal(profile),**{mid:make_baseline(mid) for mid in FAST_METHODS[1:]}}
    atomic_json(out/'source_parameter_protocol.json',{'parameters':{mid:getattr(m,'benchmark_parameters',None) for mid,m in variants.items()},'scope':'Same 4096-bit logos and hosts, declared defaults, not native reproduction; separate from primary calibrated ranking.'})
    store=run(root,manifest,profile,sub,FAST_METHODS,'all',seed,max_hosts,None,variants,workers,condition_ids)
    frame=store.frame();store.db.close();cov=json.loads((sub/'progress_all.json').read_text())
    reviewer_analysis(sub,frame)
    progress(out,'source-parameters',cov['planned'],cov['complete'],cov['failed'],start,final=True)
