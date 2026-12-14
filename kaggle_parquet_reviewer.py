# Paste this entire file into ONE Kaggle cell (Internet ON, Accelerator None).
import os, sys, json, shutil, time, zipfile, subprocess
from pathlib import Path
from IPython.display import display, FileLink

GITHUB = 'https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git'
WORK = Path('/kaggle/working'); REPO = WORK/'JA_SPSSP_checkout'
DATA = WORK/'CJ_PSSP_benchmark_data'
SEED = 42; WORKERS = 'auto'; START = time.monotonic()
WORK.mkdir(parents=True, exist_ok=True); os.chdir(WORK)
os.environ.update({k:'1' for k in ('PSSP_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','PYTHONUNBUFFERED')})
os.environ.update(MPLBACKEND='Agg', DEBIAN_FRONTEND='noninteractive')
for k in ('PSSP_DEADLINE','PSSP_GATE_POLICY','PSSP_FAST'): os.environ.pop(k,None)

def run(*args, cwd=None, check=True):
    cmd=list(map(str,args)); print('\n>>>', ' '.join(cmd),flush=True)
    return subprocess.run(cmd,cwd=cwd,check=check).returncode

def read(p): return json.loads(p.read_text()) if p.exists() else {}

def elapsed(): return (time.monotonic()-START)/3600

print('STEP 1 — Clone latest source; keep dataset and results caches')
if REPO.exists(): shutil.rmtree(REPO)
run('git','clone','--branch','main','--single-branch',GITHUB,REPO)
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
assert (REPO/'tests/test_reviewer_parquet.py').exists(), 'Upload the new Parquet patch first'
cfg=read(REPO/'configs/benchmark.json')
assert cfg.get('reviewer_supplement') is True and cfg.get('reviewer_experiments') is True and cfg.get('supplement_negative_mode')=='budget'
print('Commit:',commit)
print('STEP 2 — Install dependencies and verify proposal')
run(sys.executable,'-m','pip','install','-e',REPO)
try:
    from kaggle_secrets import UserSecretsClient
    key=UserSecretsClient().get_secret('PSSP_SECRET_KEY_HEX')
    if key: os.environ['PSSP_SECRET_KEY_HEX']=key
except Exception: pass
if os.environ.get('PSSP_SECRET_KEY_HEX'): assert len(bytes.fromhex(os.environ['PSSP_SECRET_KEY_HEX']))==32
probe='from watermark_pipeline.benchmark.active_proposal import ALGORITHM,key_fingerprint; assert ALGORITHM=="ja_spssp_v2"; print(key_fingerprint())'
keyid=subprocess.check_output([sys.executable,'-c',probe],cwd=REPO,text=True).strip()[:12]
OUT=WORK/f'JA_SPSSP_Parquet_Results_{commit[:12]}_s{SEED}_{keyid}'
OUT.mkdir(exist_ok=True);(OUT/'git_commit.txt').write_text(commit+'\n')
print('STEP 3 — Chromium and tests')
run(sys.executable,'-m','playwright','install','chromium')
probe='from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n b=p.chromium.launch(headless=True,args=["--no-sandbox"]); page=b.new_page(); page.set_content("<p>probe</p>"); page.screenshot(); b.close()'
if run(sys.executable,'-c',probe,check=False):
    run(sys.executable,'-m','playwright','install','--with-deps','chromium');run(sys.executable,'-c',probe)
for pattern in ('test_ja_pssp.py','test_ja_spssp_release.py','test_cj_baseline_equations.py','test_reviewer_supplement.py','test_reviewer_parquet.py'):
    run(sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v',cwd=REPO)
run(sys.executable,'-c','import pyarrow; print("PyArrow:",pyarrow.__version__)')
print('STEP 4 — Preflight and cache the two small COCO train shards')
# Network failure here is recorded, not a gate: the integrated runner retries
# acquisition later and preserves the independent measurements if still unavailable.
preflight='''from pathlib import Path
import sys
from watermark_pipeline.benchmark.reviewer_negatives import _parquet_file, parquet_rows
p=Path(sys.argv[1])/'supplement_train_parquet_v1'/'shards';p.mkdir(parents=True,exist_ok=True)
for i in (0,1):
 f=_parquet_file(p,i); r=next(parquet_rows(f,42+i)); assert r['image']['bytes'] and '/train2017/' in r['coco_url']; print('Validated shard:',f.name,flush=True)
'''
preflight_rc=run(sys.executable,'-c',preflight,DATA,cwd=REPO,check=False)
if preflight_rc: print('Shard preflight failed; acquisition will retry during the integrated run.')
print('STEP 5 — START ALL 178,052 PLANNED MEASUREMENTS')
rc=run(sys.executable,'scripts/run_experiments.py','--config','configs/benchmark.json','--mode','fast','--track','all','--methods','all','--proposal-variant','ja_pssp','--reviewer-experiments','--reviewer-supplement','--supplement-negative-mode','budget','--data-dir',DATA,'--output',OUT,'--workers',WORKERS,'--seed',SEED,'--download','--resume','--export-zip',cwd=REPO,check=False)
print('STEP 6 — Audit and export')
import pandas as pd
expected={'normal':31232,'operational':12800,'detection':75000,'low-fpr':14700,'ablation':832,'hyperparameters':2496,'matched':9984,'security':40,'mathematics':5440,'runtime':144,'order-effects':416,'mechanism':48,'source-parameters':4080,'reviewer-supplement':20840}
assert sum(expected.values())==178052
status=read(OUT/'pipeline_status.json'); rows=[]
for stage,n in expected.items():
    r=status.get('stages',{}).get(stage,{});c=r.get('coverage',{})
    rows.append({'stage':stage,'expected':n,'planned':c.get('planned'),'complete':c.get('complete',0),'failed':c.get('failed'),'pending':c.get('pending'),'status':r.get('status'),'pass':r.get('status')=='complete' and c.get('planned')==c.get('complete')==n and c.get('failed')==c.get('pending')==0})
display(pd.DataFrame(rows))
supp=read(OUT/'reviewer_supplement/status.json'); acq=read(OUT/'reviewer_supplement/negative_acquisition.json');print('Supplement status:',json.dumps(supp,indent=2));print('Dataset acquisition:',acq)
main_ok=False; audit=None; base_ok=False
if (OUT/'all_cases.csv').exists():
    df=pd.read_csv(OUT/'all_cases.csv',low_memory=False);main=df[df.track.isin(['clean','normal','operational'])]; main_ok=len(main)==43520 and main.status.eq('complete').all()
    audit=run(sys.executable,'scripts/audit_common_inputs.py',OUT/'all_cases.csv','--expected-pairs','64','--output',OUT/'common_input_audit.json',cwd=REPO,check=False)
if (OUT/'baseline_validation.csv').exists():
    b=pd.read_csv(OUT/'baseline_validation.csv');base_ok=len(b)==64 and b.status.eq('complete').all()
supp_ok=(supp.get('measurement_complete') is True and supp.get('positive_cases_complete')==2912 and supp.get('negative_extractions_complete')==17800 and supp.get('baseline',{}).get('records')==128 and supp.get('baseline',{}).get('failed')==0 and supp.get('baseline',{}).get('unit_test_exit_code')==0)
complete=(rc==0 and status.get('status')=='complete' and all(r['pass'] for r in rows) and main_ok and audit==0 and base_ok and supp_ok)
summary={'git_commit':commit,'seed':SEED,'key_fingerprint_prefix':keyid,'benchmark_exit_code':rc,'preflight_exit_code':preflight_rc,'measurement_complete':bool(complete),'expected_stage_records':178052,'completed_stage_records':sum(r['complete'] or 0 for r in rows),'coverage':rows,'primary_cases_complete':bool(main_ok),'common_input_audit_exit_code':audit,'baseline_validation_complete':bool(base_ok),'supplement_complete':supp_ok,'negative_acquisition':acq,'elapsed_hours_before_export':elapsed(),'scientific_acceptance_gates':False,'internal_deadline_enabled':False}
(OUT/'kaggle_run_status.json').write_text(json.dumps(summary,indent=2))
run(sys.executable,'-c','from pathlib import Path; import sys; from watermark_pipeline.benchmark.compact import package_results; package_results(Path(sys.argv[1]))',OUT,cwd=REPO)
ZIP=OUT.with_suffix('.zip')
with zipfile.ZipFile(ZIP) as z:
    assert z.testzip() is None
    assert any(n.endswith('/kaggle_run_status.json') for n in z.namelist())
    archive_has_supp=any(n.endswith('/reviewer_supplement/status.json') for n in z.namelist())
for path in [OUT/'summary.csv',OUT/'runtime_profile.csv',OUT/'reviewer_supplement/new_qim_paired_summary.csv',OUT/'reviewer_supplement/detection_results.csv',OUT/'reviewer_supplement/wrong_message_summary.csv']:
    if path.exists() and path.stat().st_size>1:
        try: print(path.name);display(pd.read_csv(path))
        except pd.errors.EmptyDataError: pass
print('Completed records:',summary['completed_stage_records'],'/ 178052')
print('FINAL STATUS:', 'COMPLETE' if complete and archive_has_supp else 'INCOMPLETE — partial results preserved')
print('Elapsed hours:',round(elapsed(),3),'Result ZIP:',ZIP)
display(FileLink(ZIP.name))
