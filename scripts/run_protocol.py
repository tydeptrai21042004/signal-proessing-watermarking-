"""Deadline-free orchestration, with explicit completeness and ZIP export."""
import json, os, subprocess, sys, time, csv, shutil
from pathlib import Path
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS, DETECTION_IDS, SENSITIVITY_IDS, atomic_json, worker_count


def launch(cmd, env):
    # A legacy notebook or parent shell may still export the old deadline.
    e={**env}; e.pop('PSSP_DEADLINE',None)
    print('\n=== '+ ' '.join(map(str,cmd))+' ===',flush=True)
    rc=subprocess.run(cmd,env=e).returncode
    return ('finished' if rc==0 else 'failed'),rc


def package(out):
    """Publication-only archive; no caches, databases or redundant bit strings.
    Exact case-level scalar records, conditions, profile and provenance remain.
    The local SQLite database is retained for resume and bit-level auditing.
    """
    from watermark_pipeline.benchmark.compact import package_results
    return package_results(out)


def orchestrate(args):
    started=time.time()
    if args.time_budget_hours not in (None,0):
        print('Legacy --time-budget-hours ignored: internal deadlines are disabled.',flush=True)
    root=Path(__file__).resolve().parents[1]; script=root/'scripts/run_experiments.py'
    out=Path(args.output).resolve(); data=Path(args.data_dir).resolve()
    # Isolate changed protocol from earlier outputs and from other execution modes.
    if args.output=='benchmark_results_ja_spssp_v2': out=out.with_name('benchmark_results_ja_spssp_v2_'+args.mode)
    if args.data_dir=='benchmark_data': data=data.with_name('benchmark_data_'+args.mode)
    out.mkdir(parents=True,exist_ok=True)
    fast=args.mode=='fast'; smoke=args.mode=='smoke'; workers=worker_count(args.workers or 'auto')
    methods=FAST_METHODS if not smoke else ['proposal','dc_dm']
    # Check all retained receiver-access labels before downloading/calibrating.
    from watermark_pipeline.benchmark.runner import access, code_hash
    for method in FAST_METHODS: access(method)
    if args.methods not in (['primary'],['all']): raise SystemExit('Fast protocol fixes method selection; use --mode full for custom methods.')
    dev=10 if fast else 2; test=10 if fast else 2; negatives=4900 if fast else 8
    hosts=None if fast else (1 if smoke else 3)
    # Smoke/pilot intentionally use tiny local disjoint datasets unless --download.
    download=fast or args.download
    env={**os.environ,'PSSP_FAST':'1','PSSP_NUM_THREADS':'1','PYTHONUNBUFFERED':'1','MPLBACKEND':'Agg'}
    env.pop('PSSP_DEADLINE',None)
    base=[sys.executable,str(script),'--mode','full','--data-dir',str(data),'--output',str(out),'--seed',str(args.seed),'--workers',str(workers),'--dev-per-source',str(dev),'--test-per-source',str(test),'--negative-hosts',str(negatives),'--resume','--proposal-variant',args.proposal_variant]
    if args.reviewer_experiments: base.append('--reviewer-experiments')
    from watermark_pipeline.benchmark.active_proposal import gate_policy,key_fingerprint
    config={'gate_policy':gate_policy(),'key_fingerprint':key_fingerprint(),'code_sha256':code_hash(),'mode':args.mode,'seed':args.seed,'workers':workers,'dev_per_source':dev,'test_per_source':test,'negative_hosts':negatives,'methods':methods,'normal_conditions':60,'payloads_per_host':2,'reviewer_experiments':args.reviewer_experiments,'reviewer_supplement':args.reviewer_supplement,'supplement_negative_mode':args.supplement_negative_mode if args.reviewer_supplement else None,'operational_conditions':24,'include_diagnostics':args.include_diagnostics,'proposal_variant':args.proposal_variant,'diagnostic_host_limit':(12 if fast else hosts) if args.include_diagnostics else 0,'ablation_host_limit':8 if fast else hosts,'sensitivity_dev_limit':12 if fast else hosts,'sensitivity_conditions':sorted(SENSITIVITY_IDS),'detection_conditions':sorted(DETECTION_IDS),'matched_targets':[35,40,45,50],'matched_host_limit':12 if fast else hosts,'security_host_limit':8 if fast else hosts,'download':download}
    cfg=out/'fast_config.json'
    if cfg.exists():
        old=json.loads(cfg.read_text()); old.pop('workers',None); compare={k:v for k,v in config.items() if k!='workers'}
        if old!=compare: raise SystemExit('Protocol changed: choose a fresh output directory.')
    atomic_json(cfg,config)
    stages=[]
    def add(name,extra): stages.append((name,base+['--track',name]+extra))
    if not (data/'manifest.json').exists(): add('prepare',['--download'] if download else [])
    else:
        mf=json.loads((data/'manifest.json').read_text())
        if fast:
            from collections import Counter
            counts=Counter((r['dataset'],r['split']) for r in mf['hosts']); expected={('bundled','test'):12,('div2k','test'):10,('coco','test'):10,('div2k','development'):10,('coco','development'):10,('coco','negative_calibration'):1100,('coco','negative_test'):3800}
            if mf['mode']!='expanded' or counts!=expected: raise SystemExit('Existing manifest does not match fast protocol; choose fresh --data-dir.')
    # Historical random-payload regressions are manual, not part of the two-logo protocol.
    if not (out/'public_profile.json').exists(): add('calibrate',[])
    common=['--methods',*methods]+(['--max-hosts',str(hosts)] if hosts else [])
    short=['--case-limit','2'] if smoke else (['--case-limit','5'] if not fast else [])
    add('normal',common+short)
    add('operational',common+short)
    if args.include_diagnostics: add('diagnostics',['--methods',*methods,'--max-hosts',str(12 if fast else hosts)]+short)
    add('detection',['--methods',*methods,'--condition-ids',*sorted(DETECTION_IDS)]+short)
    add('low-fpr',[])
    add('ablation',['--max-hosts',str(8 if fast else hosts),'--condition-ids',*sorted(SENSITIVITY_IDS)]+short)
    add('hyperparameters',['--sensitivity-dev-limit',str(12 if fast else hosts),'--condition-ids',*sorted(SENSITIVITY_IDS)]+short)
    add('matched',['--max-hosts',str(12 if fast else hosts)]+short)
    add('security',['--max-hosts',str(8 if fast else hosts)])
    add('mathematics',[])
    if args.reviewer_experiments:
        add('order-effects',['--max-hosts',str(8 if fast else hosts)])
        add('mechanism',['--max-hosts',str(8 if fast else hosts)])
        add('source-parameters',['--max-hosts',str(3 if fast else hosts)]+([] if fast else ['--condition-ids','clean','N02','R02']))
    add('runtime',['--max-hosts','3' if fast else '1'])
    add('baseline-validation',['--methods',*[m for m in methods if m!='proposal'],'--max-hosts','1' if smoke else '2'])
    if args.reviewer_supplement:
        extra=['--supplement-negative-mode',args.supplement_negative_mode,'--supplement-download-workers',str(args.supplement_download_workers)]
        if not fast:extra.append('--supplement-smoke')
        if args.supplement_annotations:extra+=['--supplement-annotations',str(args.supplement_annotations.resolve())]
        if args.supplement_train_archive:extra+=['--supplement-train-archive',str(args.supplement_train_archive.resolve())]
        add('reviewer-supplement',extra)
    status={'gate_policy':gate_policy(),'mode':args.mode,'budget_hours':None,'deadline_enabled':False,'stages':{},'status':'running'}; atomic_json(out/'pipeline_status.json',status)
    prerequisite=True
    for name,cmd in stages:
        stage_started=time.monotonic()
        dependencies={
            'detection': ('normal','operational'),
            'low-fpr': ('normal','operational'),
            'security': ('normal','operational','detection'),
            'mathematics': ('normal','operational'),
        }.get(name,())
        def available(dep):
            r=status['stages'].get(dep,{})
            if r.get('status')=='complete': return True
            # A terminal embedding/attack failure is evidence, not a reason to
            # suppress the independent negative-detection or certificate track.
            c=r.get('coverage',{})
            return dep in ('normal','operational') and c.get('pending')==0 and c.get('complete',0)>0
        missing=[d for d in dependencies if not available(d)]
        if not prerequisite or missing: state,rc='blocked',None
        else: state,rc=launch(cmd,env)
        loc=out/('ablation' if name=='ablation' else 'hyperparameters' if name=='hyperparameters' else '')
        if name=='low-fpr': loc=out/'low_fpr'
        prog=loc/f'progress_{"all" if name=="hyperparameters" else "detection" if name=="low-fpr" else name}.json'
        record={'process':state,'returncode':rc,'budget_seconds':None,'wall_seconds':time.monotonic()-stage_started}
        if missing: record['blocked_by']=missing
        if prog.exists() and state!='blocked':
            record['coverage']=json.loads(prog.read_text())
            if record['coverage']['status']!='complete': state='incomplete'
        if name in ('normal','operational','diagnostics','detection','low-fpr','ablation','hyperparameters','matched','security','mathematics','runtime','order-effects','mechanism','source-parameters','reviewer-supplement') and state=='finished' and not prog.exists(): state='incomplete'
        if name=='baseline-validation' and state=='finished':
            f=out/'baseline_validation.csv'; records=list(csv.DictReader(f.open())) if f.exists() else []
            if not records or any(r['status']!='complete' for r in records): state='incomplete'
        record['status']='complete' if state=='finished' else state; status['stages'][name]=record
        if name in ('prepare','calibrate') and state!='finished': prerequisite=False
        if name=='prepare' and state=='finished': shutil.copyfile(data/'manifest.json',out/'dataset_manifest.json')
        atomic_json(out/'pipeline_status.json',status)
    if (data/'manifest.json').exists():
        export_manifest=json.loads((data/'manifest.json').read_text()); export_manifest['payload_protocol']='original_two_logos_v1'; from watermark_pipeline.benchmark.data import payload_manifest; export_manifest['watermarks']=payload_manifest(root); atomic_json(out/'dataset_manifest.json',export_manifest)
    if (out/'all_cases.csv').exists():
        state,rc=launch([sys.executable,str(root/'scripts/generate_report.py'),str(out)],env)
        status['stages']['report']={'status':'complete' if state=='finished' else state,'returncode':rc}
    else: status['stages']['report']={'status':'blocked'}
    from watermark_pipeline.benchmark.reviewer import evidence_map
    evidence_map(out)
    status['status']='complete' if all(x['status']=='complete' for x in status['stages'].values()) else 'incomplete'
    status['elapsed_seconds']=time.time()-started; atomic_json(out/'pipeline_status.json',status)
    with (out/'runtime_profile.csv').open('w',newline='') as f:
        columns=['stage','status','budget_seconds','wall_seconds','planned','complete','failed','pending','elapsed_seconds','eta_seconds']; writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); writer.writeheader()
        for name,r in status['stages'].items(): writer.writerow({'stage':name,'status':r['status'],'budget_seconds':r.get('budget_seconds'),'wall_seconds':r.get('wall_seconds'),**{k:v for k,v in r.get('coverage',{}).items() if k!='status'}})
    lines=['# Image watermarking execution report','',f"Mode: {args.mode}; pipeline status: **{status['status']}**.",f"Compute and reporting elapsed: {status['elapsed_seconds']/3600:.3f} hours.",'','| Stage | Status | Complete / planned | Failed | Pending |','|---|---|---:|---:|---:|']
    for name,r in status['stages'].items():
        c=r.get('coverage',{}); lines.append(f"| {name} | {r['status']} | {c.get('complete','—')} / {c.get('planned','—')} | {c.get('failed','—')} | {c.get('pending','—')} |")
    lines.extend(['',f'Acceptance policy: {gate_policy()}. Measurement-first execution is unconditional; complete means measurements were produced, not that embedding constraints passed; check clean BER, actual RGB distortion, and measured coverage.','Conditional metric means use successful cases; coverage and failure-aware BER are reported separately. An incomplete stage must not be represented as a complete scientific experiment.','Standard multi-method detection uses at most 500 calibration hosts; the dedicated proposal low-FPR track uses 1100 calibration and 3800 test hosts in expanded mode. Report measured confidence bounds, not guaranteed FPR. Fast-mode ablation and sensitivity use the declared 13-condition subset. Reviewer order-effect experiments are separate from headline single-attack and operational metrics. Every host uses the same two manuscript watermark assets.','See fast_config.json, dataset_manifest.json, coverage.csv and pipeline_status.json for the exact scope.'])
    if args.reviewer_supplement: lines.append('Reviewer supplement: see reviewer_supplement/status.json and progress_reviewer-supplement.json. Extra payloads and QIM controls are excluded from the primary ranked registry. FPR operating points are measured, not acceptance gates.')
    (out/'final_report.md').write_text('\n'.join(lines)+'\n')
    if (args.export_zip or fast) and os.getenv("PSSP_PAPER_ONLY") != "1":
        archive,omitted=package(out)
        if omitted:
            status['status']='incomplete'; status['archive_omissions']=omitted; atomic_json(out/'pipeline_status.json',status)
    print('PIPELINE STATUS:',status['status'],flush=True)
    return 0 if status['status']=='complete' else 2
