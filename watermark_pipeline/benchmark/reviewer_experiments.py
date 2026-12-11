"""Supplementary experiments for one PSSP proposal. No second headline method.
All order controls and synthetic channel checks are separately labelled. Reports
are descriptive on successful matched cases, with missing/failure counts.
"""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .fast_runtime import atomic_json,progress,stratified_hosts,FAST_METHODS
from .data import host_image
from .active_proposal import Proposal,Profile
from .runner import run,conditions,access

METRICS=('nc','ber','ncc')
KEY=['host','payload','track','case','seed']

def order_experiment(root,manifest,profile,out,seed,workers,max_hosts):
    """Same fixed images/payloads, A→B, B→A, A and B; no diagnostic headline score."""
    out=Path(out); start=time.monotonic(); sub=out/'order_effects'
    control=profile.modified(registration=False)
    variants={'proposal':Proposal(profile),'A03_registration_disabled':Proposal(control)}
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
    from .cj_pssp import B,groups,allocate_integer,harmonic_decode
    out=Path(out); start=time.monotonic(); rows=[]
    hosts=stratified_hosts([h for h in manifest['hosts'] if h['split']=='test'],max_hosts)
    for h in hosts:
        g=groups(host_image(h['path']))
        for d in (-65,-17,0,17,65,128):
            want=np.clip(np.full(g.shape[:2],d),-g.sum(2), (255-g).sum(2)); y=allocate_integer(g,want)
            diff=y.astype(np.int32)-g; actual=int(np.sum(diff**2,dtype=np.int64))
            cap=np.where(want[:,:,None]>=0,255-g,g); left=np.abs(want).copy(); expected=0
            for j in range(1,256):
                take=np.minimum(left,(cap>=j).sum(2)); expected+=int(np.sum(take*(2*j-1),dtype=np.int64)); left-=take
                if not left.any():break
            rows.append({'host':h['id'],'requested_sum':d,'energy':actual,'exact_energy':expected,'sum_errors':int(np.count_nonzero(diff.sum(2)!=want)),'orthogonality_error':float(np.max(abs(B@B.T-np.eye(2)))),'status':'complete'})
    frame=pd.DataFrame(rows);frame.to_csv(out/'mechanism_cases.csv',index=False)
    atomic_json(out/'mechanism_summary.json',{'cases':len(rows),'energy_mismatches':int((frame.energy!=frame.exact_energy).sum()) if len(frame) else 0,'sum_errors':int(frame.sum_errors.sum()) if len(frame) else 0,'scope':'Fixed-sum separable integer allocation on actual host pixels; not global joint projection optimality.'})
    progress(out,'mechanism',len(rows),len(rows),0,start,final=True)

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
        a=pd.read_csv(path,low_memory=False);paired_metrics(a,comparators=['A03_registration_disabled']).to_csv(out/'reviewer_registration_ablation.csv',index=False)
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
