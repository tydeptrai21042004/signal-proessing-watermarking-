#!/usr/bin/env python3
"""Paper-only export. Read-only with respect to the measured result directory."""
import argparse, csv, hashlib, io, json, os, shutil, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath

# Explicit allowlist, not a recursive copy of large caches or diagnostic traces.
TABLES=set('''summary.csv coverage.csv failures.csv method_runtime.csv rank_agreement.csv ber_host_bootstrap.csv order_interaction.csv paired_tests.csv detection_positive_coverage.csv detection_results.csv outcome_results.csv baseline_validation.csv matched_calibration.csv distortion_matched.csv matched_case_quality.csv security_cases.csv security_summary.csv mathematical_validation.csv margin_vulnerability.csv family_summary.csv generalization_summary.csv runtime_profile.csv release_audit.csv reviewer_evidence.csv sequential_runtime_summary.csv sequential_attempt_runtime.csv sequential_runtime_cases.csv runtime_breakdown.csv projection_energy.csv certified_embeddings.csv reviewer_paired_metrics.csv reviewer_strata.csv reviewer_access_summary.csv reviewer_stage_metrics.csv reviewer_order_effects.csv mechanism_cases.csv reviewer_detection_audit.csv reviewer_registration_ablation.csv source_equation_audit.csv guarded_equivalence.csv embedding_results.csv attack_results.csv margin_distributions.csv robustness_summary.csv new_qim_paired_comparison.csv new_qim_paired_summary.csv detection_coverage.csv wrong_message_summary.csv wrong_message_host_summary.csv bank_identification_summary.csv'''.split())
META=set('''common_input_audit.json release_audit.json baseline_calibration.json fast_config.json dataset_manifest.json public_profile.json run_identity.json pipeline_status.json detection_scope.json baseline_validation.json math_certificate.json calibration_candidates.json ablation_scope.json git_commit.txt kaggle_run_status.json final_report.md reviewer_order_coverage.json mechanism_summary.json reviewer_analysis_scope.json source_parameter_protocol.json status.json identity.json negative_identity.json supplement_profile.json point_calibration.json baseline_status.json negative_acquisition.json supplement_dataset_manifest.json negative_plan.json failed_tasks.json control_calibration_candidates.json'''.split())
# Preserve the identities and scalar values required for host-paired statistics.
CASE_COLS=set('''id method access dataset host payload track case family status error seed attack_seed calibration_seen payload_bits outcome ber nc ncc bit_accuracy exact_recovery recovery psnr ssim mse clean_psnr clean_ssim embed_ms extract_ms registration_coverage safe_set_violation_count realized_target_coordinate_rmse min_identity_margin actual_clean_rgb_sse ber_bound native_height native_width'''.split()) | {f'vulnerable_{i:02d}' for i in range(1,11)}
SCORE_COLS=set('''host dataset split method access track case reference payload status score bank_max logo1 logo2 random1 random2 random3 error'''.split())
FOLDERS={'ablation','hyperparameters','low_fpr','source_parameters','order_effects','matched','security','mathematics','reviewer_supplement','baseline_validation','figures','diagnostics','reviewer_order_effects','order_effects'}
BLOCK={'cache','embeddings','negative_cache','checkpoints','__pycache__'}
PLOTS={'normal_nc.pdf','operational_nc.pdf','normal_nc_pareto.pdf','operational_nc_pareto.pdf','matched_normal_nc.pdf','matched_operational_nc.pdf','roc_clean.pdf','margin_vulnerability.pdf','security.pdf','bound.pdf'}

# Compact analysis bundle: curated summaries and audit metadata only.
COMPACT_TABLES=set('''summary.csv coverage.csv failures.csv paired_tests.csv ber_host_bootstrap.csv distortion_matched.csv detection_results.csv wrong_message_summary.csv wrong_message_host_summary.csv reviewer_evidence.csv runtime_profile.csv baseline_validation.csv mathematical_validation.csv new_qim_paired_summary.csv'''.split())
COMPACT_META=set('''pipeline_status.json kaggle_run_status.json common_input_audit.json release_audit.json final_report.md status.json'''.split())

def allowed(rel):
    if any(x in BLOCK for x in rel.parts) or any(x not in FOLDERS for x in rel.parts[:-1]): return False
    n=rel.name
    return n in TABLES or n in META or n in {'all_cases.csv','negative_scores.csv'} or (n.startswith('progress_') and n.endswith('.json')) or ('figures' in rel.parts and n in PLOTS)

def copy_selected(src, dest, compact=False):
    included=[]; skipped=0
    for p in sorted(src.rglob('*')):
        if not p.is_file() or p.is_symlink(): continue
        rel=p.relative_to(src)
        if not allowed(rel): skipped+=1;continue
        if compact:
            # Only compact summary and audit files; omit case-level records and figures.
            keep_name=rel.name in COMPACT_TABLES or rel.name in COMPACT_META
            keep_summary=(rel.parent.name in {'ablation','hyperparameters','low_fpr'} and rel.name in {'summary.csv','detection_results.csv'})
            if not (keep_name or keep_summary): skipped+=1;continue
        q=dest/rel;q.parent.mkdir(parents=True,exist_ok=True)
        if p.name in {'all_cases.csv','negative_scores.csv','matched_case_quality.csv'}:
            cols=CASE_COLS if p.name=='all_cases.csv' else SCORE_COLS if p.name=='negative_scores.csv' else set('method host payload case track clean_psnr ber nc ncc target_psnr psnr_offset target_within_tolerance integer_certified development_supported'.split())
            with p.open(newline='',encoding='utf-8') as f, q.open('w',newline='',encoding='utf-8') as g:
                r=csv.DictReader(f); names=[x for x in (r.fieldnames or []) if x in cols]
                if names:
                    w=csv.DictWriter(g,fieldnames=names,extrasaction='ignore');w.writeheader();w.writerows(r)
        else: shutil.copyfile(p,q)
        included.append(str(rel))
    return included,skipped

def load(p): return json.loads(p.read_text())

def tables_and_plots(stage):
    import pandas as pd
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    messages=[]; figures=stage/'figures';figures.mkdir(exist_ok=True)
    for folder in ('','ablation','hyperparameters','source_parameters'):
        p=stage/folder/'all_cases.csv'
        if not p.is_file() or p.stat().st_size<2:continue
        f=pd.read_csv(p,low_memory=False)
        if not {'method','track','case','status'}.issubset(f):continue
        metrics=[c for c in ('nc','ncc','ber','clean_psnr','ssim','recovery','extract_ms') if c in f]
        keys=['method','track','case']; ok=f[f.status=='complete']
        counts=f.groupby(keys,dropna=False).status.agg(attempted='size',complete=lambda x:(x=='complete').sum())
        agg=counts.join(ok.groupby(keys,dropna=False)[metrics].mean()).reset_index()
        agg.to_csv(p.parent/'attack_level_summary.csv',index=False)
        if folder in ('ablation','hyperparameters') and 'nc' in ok:
            g=ok[ok.track.isin(['normal','operational'])].groupby(['method','track']).nc.mean().unstack()
            if not g.empty:
                ax=g.plot.barh(figsize=(8,max(3,len(g)*.35)),xlim=(0,1));ax.set_xlabel('Mean NC (declared subset)');ax.figure.tight_layout();ax.figure.savefig(figures/f'{folder}_nc.pdf');plt.close(ax.figure)
    return messages

def illustrate(src, stage, repo, limit):
    """Replay fixed measured cases only, verify source identity and image hashes."""
    if not limit:return [],['Illustrations disabled by request.']
    sys.path.insert(0,str(repo))
    import numpy as np
    from PIL import Image, ImageDraw
    from watermark_pipeline.benchmark.runner import code_hash,conditions,apply
    from watermark_pipeline.benchmark.active_proposal import Profile,Proposal,key_fingerprint
    from watermark_pipeline.benchmark.data import host_image,payloads
    from watermark_pipeline.benchmark.workflows import Engine,pixel_hash
    from watermark_pipeline.shared.metrics import nc,ber
    identity=load(src/'run_identity.json');profile=Profile.load(src/'public_profile.json')
    if identity['code_sha256']!=code_hash():raise ValueError('Original benchmark code hash differs; use original checkout for illustrations.')
    expected=identity['environment']['key_fingerprint']
    if key_fingerprint()!=expected:raise ValueError('Original key fingerprint differs; provide the original key (not exported).')
    manifest=load(src/'dataset_manifest.json');hosts={h['id']:h for h in manifest['hosts'] if h['split']=='test'}
    seed=int(identity['seed']); payload=dict(payloads(repo))['logo1']; lookup={c.id:(t,c) for t,c in conditions('all')}
    cases=('clean','N02','R02'); index={}
    with (src/'all_cases.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r.get('method')=='proposal' and r.get('payload')=='logo1' and r.get('case') in cases and r.get('track')==lookup[r['case']][0]:index[(r['host'],r['case'])]=r
    folder=stage/'illustrations';folder.mkdir(exist_ok=True);records=[];notes=[]
    for dataset in sorted({h['dataset'] for h in hosts.values()})[:limit]:
        # Fixed lexicographic host, never select based on NC/PSNR.
        h=min((h for h in hosts.values() if h['dataset']==dataset),key=lambda x:x['id'])
        try:
            x=host_image(h['path']); assert pixel_hash(x)==h['pixel_sha256'],'Host hash mismatch'
            m=Proposal(profile);marked,key=m.embed(x,payload)
            assert all(index[(h['id'],c)]['status']=='complete' for c in cases),'Selected case incomplete'
            assert pixel_hash(marked)==index[(h['id'],'clean')]['attack_input_sha256'],'Marked image hash mismatch'
            imgs=[('Host',x),('Original watermark',payload)]; local=[]
            with Engine() as engine:
                for cid in cases:
                    t,c=lookup[cid];r=index[(h['id'],cid)]
                    y,_=apply(engine,marked,t,c,int(r['attack_seed']));pred=m.extract(y,key)
                    assert pixel_hash(y)==r['attack_output_sha256'],'Attack output hash mismatch'
                    assert abs(nc(payload,pred)-float(r['nc']))<1e-8 and abs(ber(payload,pred)-float(r['ber']))<1e-8,'Replayed metric mismatch'
                    imgs.extend([(f'{cid} image',y),(f'{cid} recovered (NC {float(r["nc"]):.4f})',pred)])
                    local.append({'dataset':dataset,'host':h['id'],'payload':'logo1','case':cid,'nc':r['nc'],'ber':r['ber'],'attack_output_sha256':r['attack_output_sha256'],'panel':dataset+'.png'})
            # Eight tiles in one lossless PNG per dataset; 320px previews, not new measurements.
            side=320;cellw=336;cellh=354;canvas=Image.new('RGB',(4*cellw,2*cellh),'white');draw=ImageDraw.Draw(canvas)
            for i,(label,a) in enumerate(imgs):
                xx=(i%4)*cellw;yy=(i//4)*cellh;im=Image.fromarray(a).convert('RGB');im.thumbnail((side,side),Image.Resampling.LANCZOS if a.ndim==3 else Image.Resampling.NEAREST)
                if a.ndim==2:im=Image.fromarray(a).convert('RGB').resize((side,side),Image.Resampling.NEAREST)
                canvas.paste(im,(xx+(cellw-im.width)//2,yy+(side-im.height)//2));draw.text((xx+8,yy+side+5),label,fill='black')
            canvas.save(folder/(dataset+'.png'),optimize=True);records.extend(local)
        except Exception as exc:notes.append(f'{dataset}/{h["id"]}: {type(exc).__name__}: {exc}')
    if records:
        with (folder/'examples.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return records,notes

def package_paper(source, destination=None, repo=None, examples=3, compact=False):
    source=Path(source).resolve();repo=Path(repo or Path(__file__).resolve().parent).resolve()
    dest=Path(destination or source.with_name(source.stem+'_PAPER.zip')).resolve()
    if dest==source or dest.suffix.lower()!='.zip' or (source.is_dir() and source in dest.parents):raise ValueError('Choose a separate ZIP destination outside the result directory.')
    if not 0<=examples<=3:raise ValueError('Examples must be 0–3.')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='paper_export_',dir=dest.parent) as tmp:
        tmp=Path(tmp);stage=tmp/'paper';stage.mkdir();src=source
        if source.is_file():
            src=tmp/'input';src.mkdir()
            with zipfile.ZipFile(source) as z:
                roots={PurePosixPath(n).parts[0] for n in z.namelist() if n and not n.endswith('/')}
                if len(roots)!=1:raise ValueError('Expected one top-level result folder in the original ZIP.')
                for i in z.infolist():
                    rel=PurePosixPath(i.filename)
                    if i.is_dir() or rel.is_absolute() or '..' in rel.parts or len(rel.parts)<2:continue
                    rel=Path(*rel.parts[1:]);
                    if allowed(rel):
                        q=src/rel;q.parent.mkdir(parents=True,exist_ok=True)
                        with z.open(i) as f,q.open('wb') as g:shutil.copyfileobj(f,g)
        if not src.is_dir() or not (src/'summary.csv').is_file():raise FileNotFoundError('Result folder must contain summary.csv.')
        included,skipped=copy_selected(src,stage,compact=compact)
        notes=[]
        if not compact:
            try:tables_and_plots(stage)
            except Exception as e:notes.append(f'Additional plots/tables: {type(e).__name__}: {e}')
        records=[]
        if not compact:
            try:records,more=illustrate(src,stage,repo,examples);notes.extend(more)
            except Exception as e:notes.append(f'Illustrations unavailable: {type(e).__name__}: {e}')
        required=(['summary.csv','pipeline_status.json','coverage.csv','kaggle_run_status.json'] if compact else ['summary.csv','pipeline_status.json','coverage.csv','public_profile.json','dataset_manifest.json','kaggle_run_status.json','reviewer_supplement/status.json','reviewer_supplement/detection_results.csv','distortion_matched.csv','ablation/summary.csv','hyperparameters/summary.csv'])
        missing=[n for n in required if not (stage/n).is_file()]
        manifest={'policy':'compact_analysis_v1' if compact else 'paper_only_v1','source':source.name,'source_measurement_status_unchanged':True,'missing_expected_files':missing,'illustrative_panels':len({r['panel'] for r in records}),'illustrative_cases':len(records),'notes':notes,'selected_source_files':included,'excluded_source_file_count':skipped,'omissions':'Compact mode includes summary/audit tables only; it omits case-level CSVs, plots and image examples. Use the original complete results ZIP for drill-down analysis.' if compact else 'Raw bit strings, wrong-message per-reference rows, full stage traces, SQLite, image caches and non-selected plots. Scalar case/score columns are reduced; new bit-level analysis requires originals.','files':{str(p.relative_to(stage)):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(stage.rglob('*')) if p.is_file()}}
        (stage/'PAPER_EXPORT_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
        readme=('# Compact analysis results\n\nThis ZIP contains the main summary and audit tables for quick review. It omits case-level CSVs, plots and image panels. Measurements were not changed. For host-level drill-down or new analyses, use the original full results ZIP. See PAPER_EXPORT_MANIFEST.json for the exact included files and omissions.\n' if compact else '# Paper-only results\n\nExisting measurements are unchanged. Use summary.csv, attack_level_summary.csv, paired/strata tables, matched results, ablation and hyperparameter subfolders, detection and reviewer supplement tables. Illustrations are fixed examples, replayed and checked against recorded hashes/metrics, not cherry-picked. See PAPER_EXPORT_MANIFEST.json for exclusions and unavailable items. Keep the original local results if further auditing is required.\n')
        (stage/'README_PAPER.md').write_text(readme)
        archive=tmp/'paper.zip'
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in sorted(stage.rglob('*')):
                if p.is_file():z.write(p,Path('paper_results')/p.relative_to(stage))
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None:raise OSError('ZIP integrity check failed')
        os.replace(archive,dest)
    print(f'PAPER ZIP: {dest} ({dest.stat().st_size/1024**2:.2f} MiB)')
    print('Illustrative panels:',manifest['illustrative_panels'],'/ requested:',examples)
    original=source if source.is_file() else source.with_suffix('.zip')
    if original.is_file() and original!=dest: print(f'Original ZIP: {original.stat().st_size/1024**2:.2f} MiB; paper ZIP: {dest.stat().st_size/original.stat().st_size:.1%} of original')
    if missing:print('Missing expected files:',missing)
    for note in notes:print(note)
    return dest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source');p.add_argument('--output');p.add_argument('--repo');p.add_argument('--examples',type=int,default=3);p.add_argument('--compact',action='store_true',help='Export summary/audit tables only; omit case-level CSVs and figures.');a=p.parse_args();package_paper(a.source,a.output,a.repo,a.examples,a.compact)
