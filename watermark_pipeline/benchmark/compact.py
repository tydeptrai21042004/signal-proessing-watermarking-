"""Compact reproducible scalar result archive, with explicit exclusions."""
from pathlib import Path
import csv,json,zipfile,io

# Explicit output allowlist, including all measured scalar cases and provenance.
NAMES={'common_input_audit.json','sequential_attempt_runtime.csv','embedding_regression.csv','historical_embedding_regression.csv','runtime_breakdown.csv','release_audit.json','release_audit.csv','detection_positive_coverage.csv','control_calibration_candidates.json','reviewer_evidence.csv','sequential_runtime_cases.csv','sequential_runtime_summary.csv','method_runtime.csv','baseline_calibration.json','runtime_profile.csv','README.md','final_report.md','fast_config.json','dataset_manifest.json','public_profile.json','run_identity.json','pipeline_status.json','runtime_profile.csv','coverage.csv','summary.csv','rank_agreement.csv','ber_host_bootstrap.csv','order_interaction.csv','paired_tests.csv','detection_scope.json','detection_results.csv','outcome_results.csv','wrong_message_scores.csv','baseline_validation.csv','baseline_validation.json','all_cases.csv','negative_scores.csv','journey_stages.csv','failures.csv','matched_calibration.csv','distortion_matched.csv','security_negative_max.csv','security_cases.csv','security_summary.csv','mathematical_validation.csv','math_certificate.json','margin_vulnerability.csv','calibration_candidates.json','ablation_scope.json','family_summary.csv','generalization_summary.csv','git_commit.txt','kaggle_run_status.json'}
NAMES.update({'ja_spssp_runtime_pilot.json','certified_embeddings.csv','matched_case_quality.csv','projection_energy.csv','robustness_distortion_points.csv','reviewer_paired_metrics.csv','reviewer_strata.csv','reviewer_access_summary.csv','reviewer_stage_metrics.csv','reviewer_order_effects.csv','reviewer_order_coverage.json','mechanism_cases.csv','mechanism_summary.json','reviewer_detection_audit.csv','reviewer_registration_ablation.csv','reviewer_analysis_scope.json','source_parameter_protocol.json'})
EXCLUDE_COLUMNS={'prediction','truth','trace','condition'}
# condition definitions and stage parameters remain reproducible from case IDs,
# seed, source commit and the frozen profile; retain stage parameters where present.

def package_results(out,deadline=None):
    # Legacy deadline argument is accepted but ignored; export all allowed files.
    out=Path(out); dest=out.with_suffix('.zip'); tmp=dest.with_suffix('.part.zip')
    files=[]
    for p in out.rglob('*'):
        if not p.is_file(): continue
        rel=p.relative_to(out)
        if any(x in rel.parts for x in ('embeddings','negative_cache','checkpoints','__pycache__')): continue
        if p.name=='pipeline_status.json': continue
        if 'reviewer_supplement' in rel.parts:
            if 'cache' not in rel.parts and p.suffix in ('.csv','.json','.log','.md','.pdf'):
                files.append(p)
            continue
        if p.name in NAMES or p.name.startswith('progress_') and p.suffix=='.json' or 'figures' in rel.parts and p.suffix=='.pdf': files.append(p)
    files.sort(key=lambda p:(p.suffix=='.csv' and p.name in {'all_cases.csv','negative_scores.csv','journey_stages.csv'},str(p)))
    omitted=[]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6,allowZip64=True) as z:
        for p in files:
            name=str(Path(out.name)/p.relative_to(out))
            if p.suffix=='.csv' and p.name in {'all_cases.csv','negative_scores.csv','journey_stages.csv','failures.csv'}:
                with p.open(newline='',encoding='utf-8') as f:
                    reader=csv.DictReader(f)
                    cols=[x for x in (reader.fieldnames or []) if x not in EXCLUDE_COLUMNS]
                    with z.open(name,'w',force_zip64=True) as raw:
                        with io.TextIOWrapper(raw,encoding='utf-8',newline='') as stream:
                            writer=csv.DictWriter(stream,fieldnames=cols,extrasaction='ignore'); writer.writeheader(); writer.writerows(reader)
            else: z.write(p,name)
        status_path=out/'pipeline_status.json'
        if status_path.exists():
            status=json.loads(status_path.read_text())
            if omitted: status.update(status='incomplete',archive_omissions=omitted)
            z.writestr(out.name+'/pipeline_status.json',json.dumps(status,indent=2))
        z.writestr(out.name+'/archive_status.json',json.dumps({'policy':'publication_scalar_results','omitted_due_to_deadline':omitted,'local_only':['SQLite','prediction/truth bitstrings','image caches','nested execution traces (flattened stage hashes retained)','installation logs'],'recompute':'Scalar aggregate tables and paired statistics can be recomputed from retained CSVs. New bit-level scoring requires local database or rerunning the fixed code/profile.'},indent=2))
    tmp.replace(dest); print('ZIP:',dest,flush=True); return dest,omitted
