#!/usr/bin/env python3
"""Unified image-watermarking experiment entry point."""
import argparse,json,sys,os
# Avoid worker oversubscription before importing NumPy/SciPy.
for _k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[_k]=os.environ.get("PSSP_NUM_THREADS","1")
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from watermark_pipeline.benchmark.data import prepare,host_image,sha,payloads,payload_manifest,PAYLOAD_PROTOCOL
from watermark_pipeline.benchmark.active_proposal import calibrate,Profile,Proposal
from watermark_pipeline.benchmark.workflows import Engine
from watermark_pipeline.benchmark.runner import run,run_detection,ablations,BLIND,SIDE,NEW_BASELINES,stable
from watermark_pipeline.benchmark.fast_runtime import worker_count,DETECTION_IDS,SENSITIVITY_IDS,FAST_METHODS

def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',type=Path,help='JSON experiment settings'); p.add_argument('--track',choices=['prepare','calibrate','all','normal','operational','diagnostics','detection','low-fpr','ablation','hyperparameters','baseline-validation','matched','security','mathematics','runtime','order-effects','mechanism','source-parameters','reviewer-supplement'],default='all'); p.add_argument('--data-dir',default='benchmark_data'); p.add_argument('--output',default='benchmark_results_ja_spssp_v2'); p.add_argument('--download',action='store_true'); p.add_argument('--negative-hosts',type=int,default=1000); p.add_argument('--methods',nargs='+',default=['primary']); p.add_argument('--seed',type=int,default=42); p.add_argument('--max-hosts',type=int); p.add_argument('--case-limit',type=int); p.add_argument('--dev-limit',type=int); p.add_argument('--resume',action='store_true',help='SQLite always resumes completed matching cases'); p.add_argument('--mode',choices=['fast','full','smoke','pilot'],default='full'); p.add_argument('--workers',default=None); p.add_argument('--time-budget-hours',type=float,default=None,help='Deprecated compatibility option; ignored (no internal deadlines)'); p.add_argument('--export-zip',action='store_true'); p.add_argument('--dev-per-source',type=int,default=20); p.add_argument('--test-per-source',type=int,default=50); p.add_argument('--condition-ids',nargs='+'); p.add_argument('--sensitivity-dev-limit',type=int,default=None); 
    p.add_argument('--proposal-variant',choices=['ja_pssp'],default='ja_pssp',help='Only production proposal: JA-PSSP')
    p.add_argument('--include-diagnostics',action='store_true',help='Optional separate attack-order track')
    p.add_argument('--all-payloads',action=argparse.BooleanOptionalAction,default=False,help='Deprecated; extra payloads are prohibited')
    p.add_argument('--reviewer-experiments',action=argparse.BooleanOptionalAction,default=False,help='Run separate order-effect and mathematical mechanism studies')
    p.add_argument('--reviewer-supplement',action=argparse.BooleanOptionalAction,default=False,help='Run integrated six-study reviewer supplement after the original tracks')
    p.add_argument('--supplement-negative-mode',choices=['budget','existing'],default='budget')
    p.add_argument('--supplement-smoke',action='store_true',help='Use a tiny reviewer pilot only')
    p.add_argument('--supplement-annotations',type=Path)
    p.add_argument('--supplement-train-archive',type=Path)
    p.add_argument('--supplement-download-workers',type=int,default=12)
    preliminary,_=p.parse_known_args()
    if preliminary.config:
        cfg=json.loads(preliminary.config.read_text()); allowed={a.dest for a in p._actions}-{'help','config'}
        unknown=set(cfg)-allowed
        if unknown: p.error('Unknown config fields: '+', '.join(sorted(unknown)))
        p.set_defaults(**cfg)
    args=p.parse_args()
    os.environ.pop('PSSP_DEADLINE',None)
    if args.all_payloads: p.error("Only the two original watermark images are permitted; remove --all-payloads")
    if args.mode!='full':
        if args.track!='all': p.error('--mode fast/pilot/smoke orchestrates all tracks; use --mode full for individual tracks')
        from run_protocol import orchestrate
        return orchestrate(args)
    workers=worker_count(args.workers or '1'); condition_ids=set(args.condition_ids) if args.condition_ids else None
    root=Path(__file__).resolve().parents[1]; data=Path(args.data_dir); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    mf=data/'manifest.json'; profile_file=out/'public_profile.json'
    if args.track=='prepare' or not mf.exists(): manifest=prepare(root,data,args.download,args.negative_hosts,args.seed,args.dev_per_source,args.test_per_source)
    else: manifest=json.loads(mf.read_text())
    manifest={**manifest,'payload_protocol':PAYLOAD_PROTOCOL,'watermarks':payload_manifest(root)}
    if args.track=='prepare':
        mf.write_text(json.dumps(manifest,indent=2)); print(mf); return
    if args.track=='baseline-validation':
        from watermark_pipeline.benchmark.baseline_validation import validate
        from watermark_pipeline.baselines.methods import BASELINE_METHOD_IDS
        chosen=FAST_METHODS[1:] if args.methods in (['primary'],['all']) else NEW_BASELINES if args.methods==['new'] else args.methods
        unknown=set(chosen)-set(NEW_BASELINES)
        if unknown: raise SystemExit('Unknown baseline(s): '+', '.join(sorted(unknown)))
        validate(root,manifest,out,chosen,args.max_hosts or 2); return
    if args.download and manifest['mode']!='expanded': raise SystemExit('Existing local pilot manifest; run --track prepare --download first or choose a new data-dir')
    if args.seed!=manifest['seed']: raise SystemExit('Seed must match dataset manifest')
    dev=[r for r in manifest['hosts'] if r['split']=='development'][:args.dev_limit]
    for r in dev:
        if sha(r['path'])!=r['sha256']: raise SystemExit('Development image changed')
    from watermark_pipeline.benchmark.runner import code_hash,environment
    from watermark_pipeline.benchmark.active_proposal import gate_policy,key_fingerprint
    signature=stable([[(r['id'],r['sha256']) for r in dev],args.seed,code_hash(),gate_policy(),args.proposal_variant,key_fingerprint(),manifest['payload_protocol'],manifest['watermarks']])
    if args.track=='reviewer-supplement' and not profile_file.exists(): raise SystemExit('Run the main calibration first; supplementary studies require its actual profile.')
    if args.track=='calibrate' or not profile_file.exists():
        from watermark_pipeline.benchmark.baseline_calibration import tune,MAIN_TARGET
        dev_images=[host_image(r['path']) for r in dev]
        with Engine() as e:
            watermarks=[w for _,w in payloads(root)]
            import multiprocessing as mp
            from contextlib import nullcontext
            from watermark_pipeline.benchmark.fast_runtime import atomic_json
            checkpoint=out/'checkpoints'/'calibration'/stable([signature,environment()])
            checkpoint.mkdir(parents=True,exist_ok=True)
            proposal_checkpoint=checkpoint/'proposal_profile.json'
            if proposal_checkpoint.exists():
                profile=Profile.load(proposal_checkpoint)
                print('Reused completed proposal calibration',flush=True)
            else:
                with (mp.get_context('spawn').Pool(workers) if workers>1 else nullcontext(None)) as pool:
                    profile=calibrate(dev_images,e,args.seed,variant=args.proposal_variant,watermarks=watermarks,checkpoint_dir=checkpoint/'pairs',pool=pool)
                atomic_json(proposal_checkpoint,profile.as_dict())
            selected,records=tune([dev_images[i] for i in profile.metadata['dev_validation_indices']],e,args.seed,watermarks=watermarks,checkpoint_dir=checkpoint/'baselines')
        profile.metadata['baseline_parameters']={m:r['parameters'] for m,r in selected[str(MAIN_TARGET)].items()}
        profile.metadata['baseline_operating_points']=selected
        (out/'baseline_calibration.json').write_text(json.dumps(records,indent=2))
        profile.metadata['signature']=signature; profile.metadata['manifest_sha256']=sha(mf); atomic_json(profile_file,profile.as_dict())
        print('Profile validation:',profile.metadata.get('validation'),flush=True)
    else:
        profile=Profile.load(profile_file)
        if profile.metadata.get('manifest_sha256')!=sha(mf): raise SystemExit('Manifest mismatch; use a fresh output directory')
        if profile.metadata.get('signature')!=signature: raise SystemExit('Calibration arguments changed; use a fresh output directory or explicitly recalibrate')
    if args.track=='calibrate': return
    if args.track=='reviewer-supplement':
        from watermark_pipeline.benchmark.reviewer_supplement import run_supplement
        return run_supplement(manifest,profile,data,out,workers,args.supplement_negative_mode,
            args.supplement_smoke,args.supplement_annotations,args.supplement_train_archive,args.supplement_download_workers)
    ids=[]
    for x in args.methods:
        ids.extend(FAST_METHODS if x in ('primary','all') else ['proposal'] if x=='proposal' else NEW_BASELINES if x=='new' else [x])
    ids=list(dict.fromkeys(ids));
    if args.track in {'matched','security','mathematics'}:
        from watermark_pipeline.benchmark.extended import matched,security,math_validation
        if args.track=='matched': matched(root,manifest,profile,out,args.seed,workers,args.max_hosts,args.case_limit)
        elif args.track=='security': security(root,manifest,profile,out,args.seed,args.max_hosts)
        else: math_validation(root,manifest,profile,out,args.seed)
        return
    if args.track in {'order-effects','mechanism','source-parameters'}:
        from watermark_pipeline.benchmark.reviewer_experiments import order_experiment, mechanism_experiment, source_parameter_experiment
        if args.track=='order-effects': order_experiment(root,manifest,profile,out,args.seed,workers,args.max_hosts or 8)
        elif args.track=='source-parameters': source_parameter_experiment(root,manifest,profile,out,args.seed,workers,args.max_hosts or 3,condition_ids)
        else: mechanism_experiment(manifest,profile,out,args.max_hosts or 8)
        return
    if args.track=='runtime':
        from watermark_pipeline.benchmark.reviewer import sequential_runtime
        sequential_runtime(root,manifest,profile,out,args.seed,args.max_hosts or 3); return
    if args.track=='detection': run_detection(root,manifest,profile,out,ids,args.seed,args.case_limit,workers,condition_ids,negative_limit=500 if os.getenv('PSSP_FAST') else None); return
    if args.track=='low-fpr':
        run_detection(root,manifest,profile,out,['proposal'],args.seed,args.case_limit,workers,{'clean','N02','R02'},report_dir=out/'low_fpr'); return
    if args.track=='ablation':
        from watermark_pipeline.benchmark.runner import profile_identity
        variants=ablations(profile); scope={}; unique={'proposal':variants.pop('proposal')}
        fingerprints={stable(profile_identity(unique['proposal'].profile)):'proposal'}
        for name,m in variants.items():
            fingerprint=stable(profile_identity(m.profile))
            if fingerprint in fingerprints: scope[name]={'status':'mathematically_identical','equivalent_to':fingerprints[fingerprint]}
            else: unique[name]=m; fingerprints[fingerprint]=name; scope[name]={'status':'included'}
        (out/'ablation_scope.json').write_text(json.dumps(scope,indent=2))
        run(root,manifest,profile,out/'ablation',ids,'ablation',args.seed,args.max_hosts,args.case_limit,unique,workers,condition_ids); return
    if args.track=='hyperparameters':
        # Development-only sensitivity of the same mathematical operator.
        import numpy as np
        from watermark_pipeline.benchmark.fast_runtime import stratified_hosts
        from watermark_pipeline.benchmark.runner import profile_identity
        p=profile; variants={}
        for factor in (.8,.9,1.,1.1,1.2):
            variants[f'A_period_scale_{factor}']=Proposal(p.modified(period=[d*factor for d in p.core.period]))
        for h in (.15,.25,.35):
            variants[f'A_width_{h}']=Proposal(p.modified(half_width=h))
        unique={}; seen=set()
        for name,m in variants.items():
            key=stable(profile_identity(m.profile))
            if key not in seen: unique[name]=m; seen.add(key)
        dm={**manifest,'hosts':[dict(r,split='test') for r in stratified_hosts(dev,args.sensitivity_dev_limit)]}
        run(root,dm,profile,out/'hyperparameters',ids,'all',args.seed,args.max_hosts,args.case_limit,unique,workers,condition_ids); return
    run(root,manifest,profile,out,ids,args.track,args.seed,args.max_hosts,args.case_limit,workers=workers,condition_ids=condition_ids)
if __name__=='__main__': sys.exit(main())
