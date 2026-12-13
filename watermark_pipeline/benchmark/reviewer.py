"""Reviewer-facing measured evidence; never infer a completed experiment from its configuration."""
from pathlib import Path
import json, time
import numpy as np
import pandas as pd
from .data import host_image,payloads
from .runner import methods
from .fast_runtime import FAST_METHODS, stratified_hosts, progress
from watermark_pipeline.shared.metrics import ber, psnr


def sequential_runtime(root, manifest, profile, out, seed, max_hosts=3):
    """Single-process, warmed, actual embedding/extraction, no attack/IO timing."""
    out=Path(out); hosts=stratified_hosts([h for h in manifest['hosts'] if h['split']=='test'],max_hosts)
    rows=[]; start=time.monotonic(); planned=len(hosts)*len(FAST_METHODS)*3*2
    for mid,m in methods(FAST_METHODS,profile).items():
        if not hosts: break
        x=host_image(hosts[0]['path']); _,w=payloads(root,hosts[0]['id'],seed)[0]
        try:
            y,k=m.embed(x,w); m.extract(y,k)
        except Exception: pass  # measured attempts below preserve errors
        for h in hosts:
            x=host_image(h['path'])
            for label,w in payloads(root,h['id'],seed):
                for rep in range(3):

                    r=dict(method=mid,host=h['id'],payload=label,repeat=rep,status='failed')
                    t=time.perf_counter()
                    try:
                        y,k=m.embed(x,w); t1=time.perf_counter(); pred=m.extract(y,k); t2=time.perf_counter()
                        audit=getattr(m,'last_audit',{}); r['embedding_path']='continuous_projection_integer_realization' if mid=='proposal' else 'baseline'
                        r.update(status='complete',embed_ms=(t1-t)*1000,extract_ms=(t2-t1)*1000,clean_ber=ber(w,pred),clean_psnr=psnr(x,y),attempt_ms=(t2-t)*1000)
                    except Exception as exc: r.update(error=f'{type(exc).__name__}: {exc}',attempt_ms=(time.perf_counter()-t)*1000)
                    rows.append(r)


    df=pd.DataFrame(rows); df.to_csv(out/'sequential_runtime_cases.csv',index=False)
    ok=df[df.status=='complete'] if len(df) else df
    if len(ok):
        med=ok.groupby(['method','host','payload'])[['embed_ms','extract_ms']].median()
        med.groupby('method').agg(['mean','median','count']).to_csv(out/'sequential_runtime_summary.csv')
    if len(df):
        df.groupby('method').attempt_ms.agg(['mean','median','max','count']).to_csv(out/'sequential_attempt_runtime.csv')
        df['embedding_path']=df.get('embedding_path',pd.Series(index=df.index,dtype=object)).fillna('failed')
        df.groupby(['method','embedding_path']).attempt_ms.agg(mean='mean',median='median',p95=lambda x:x.quantile(.95),maximum='max',count='count').to_csv(out/'runtime_breakdown.csv')
    progress(out,'runtime',planned,len(ok),len(df)-len(ok),start,final=True)


def evidence_map(out):
    """Map each actual reviewer request to existing evidence, with explicit open items."""
    out=Path(out); rows=[]
    def add(id,request,paths,remaining):
        if not (out/'reviewer_supplement').exists(): paths=[p for p in paths if not p.startswith('reviewer_supplement/')]
        found=[p for p in paths if (out/p).is_file() and (out/p).stat().st_size>0]
        rows.append(dict(comment=id,request=request,expected_outputs='; '.join(paths),available_outputs='; '.join(found),artifact_status='present_check_coverage' if len(found)==len(paths) else 'missing_or_partial',remaining=remaining))
    add('R1.1','Distinction from QIM and guard intervals',['ablation/summary.csv','ablation_scope.json','mathematical_validation.csv','math_certificate.json','reviewer_supplement/new_qim_paired_comparison.csv','reviewer_supplement/guarded_equivalence.csv','reviewer_supplement/margin_distributions.csv'],'Explain continuous minimum-energy projection and compare direct controls; novelty and general superiority not guaranteed.')
    add('R1.2','Connection with ordered chains',['reviewer_order_effects.csv','reviewer_order_coverage.json','journey_stages.csv','generalization_summary.csv','reviewer_registration_ablation.csv'],'Discuss the uniform-period minimum-energy projection and validated canonical analysis; do not claim analytic invariance to nonlinear chains.')
    add('R1.3','Fair receiver-access and payload comparisons',['summary.csv','distortion_matched.csv','baseline_validation.csv','baseline_calibration.json','coverage.csv','reviewer_access_summary.csv','source_parameter_protocol.json','source_parameters/summary.csv','reviewer_supplement/baseline_validation/source_equation_audit.csv'],'Native-paper reproduction not certified; report unmatched and side-information cases separately.')
    add('R1.4','Empirical false positives and wrong messages',['detection_results.csv','wrong_message_scores.csv','outcome_results.csv','low_fpr/detection_results.csv','reviewer_detection_audit.csv','reviewer_supplement/detection_results.csv','reviewer_supplement/wrong_message_summary.csv'],'Check finite threshold, confidence bounds, sample count and negative/positive coverage; excluded access classes require a defined null protocol.')
    add('R1.5','Expanded dataset and recent methods',['dataset_manifest.json','summary.csv','baseline_validation.csv','reviewer_paired_metrics.csv','reviewer_strata.csv','reviewer_supplement/robustness_summary.csv'],'Verify dataset independence, the two fixed watermark hashes per host, and native source reproduction; assess additional modern methods in related work.')
    add('R2.1','Motivation and concise contributions',[],'Manuscript revision: explain why order, receiver access and task outcome change decisions; use three concise contributions.')
    add('R2.2','Reference order and updated literature',[],'Verify reviewer-suggested bibliographic records; discuss relevance, not automatic inclusion as baselines; order citations by first appearance.')
    add('R2.3','Theoretical explanation of results',['math_certificate.json','mathematical_validation.csv','projection_energy.csv','mechanism_summary.json','reviewer_order_effects.csv','reviewer_registration_ablation.csv'],'Tie observed results to realized safe-set membership, continuous projection energy, realized integer distortion, and registration; disclose limits.')
    add('R2.4','Benchmark discussion and trade-offs',['family_summary.csv','rank_agreement.csv','reviewer_paired_metrics.csv','reviewer_access_summary.csv','distortion_matched.csv','sequential_runtime_summary.csv'],'Discuss failures, access-specific ranks and confidence intervals; do not extrapolate unsupported superiority.')
    add('R2.5','Concrete future work and standard notation',[],'Manuscript revision: independent platform traces, verified native reproduction, synchronization, notation and language review.')
    df=pd.DataFrame(rows); df.loc[df.expected_outputs=='','artifact_status']='manuscript_work_required'; df.to_csv(out/'reviewer_evidence.csv',index=False)
