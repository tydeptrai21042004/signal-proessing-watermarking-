# Paste into one Kaggle cell after applying JA_SPSSP_code_changes_0ce45bb0a05c.zip.
import os,sys,json,subprocess,zipfile,time
from pathlib import Path
from IPython.display import display,FileLink
WORK=Path('/kaggle/working'); REPO=WORK/'JA_SPSSP_checkout'; DATA=WORK/'CJ_PSSP_benchmark_data'
GITHUB='https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git'; SEED=42
WORKERS='auto'; RUN_RUNTIME_PILOT=False
START=time.monotonic(); WORK.mkdir(parents=True,exist_ok=True);os.chdir(WORK)
os.environ.update(PYTHONUNBUFFERED='1',PSSP_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1',MPLBACKEND='Agg',DEBIAN_FRONTEND='noninteractive')
for k in ('PSSP_DEADLINE','PSSP_GATE_POLICY','PSSP_FAST'):os.environ.pop(k,None)
# Optional: set PSSP_SECRET_KEY_HEX in Kaggle Secrets (64 hex characters).
# If absent, the repository uses its reproducible public research-only key.
# Never treat the research key or deterministic benchmark nonce as deployment security.
try:
    from kaggle_secrets import UserSecretsClient
    value=UserSecretsClient().get_secret('PSSP_SECRET_KEY_HEX')
    if value:os.environ['PSSP_SECRET_KEY_HEX']=value
except Exception:pass
if os.environ.get('PSSP_SECRET_KEY_HEX'):
    assert len(bytes.fromhex(os.environ['PSSP_SECRET_KEY_HEX']))==32

def run(*args,cwd=None,check=True):
    cmd=list(map(str,args));print('\n>>>',' '.join(cmd),flush=True);return subprocess.run(cmd,cwd=cwd,check=check).returncode

def git(*args):return subprocess.check_output(['git',*args],cwd=REPO,text=True).strip()
def read(p):return json.loads(Path(p).read_text()) if Path(p).exists() else {}
if not (REPO/'.git').exists():run('git','clone','--branch','main',GITHUB,REPO)
else:
    assert not git('status','--porcelain','--untracked-files=no'),'Tracked local changes: use a clean checkout'
    run('git','fetch','origin','main',cwd=REPO);run('git','checkout','main',cwd=REPO);run('git','pull','--ff-only','origin','main',cwd=REPO)
COMMIT=git('rev-parse','HEAD');assert COMMIT==git('rev-parse','origin/main')
assert (REPO/'watermark_pipeline/benchmark/canonical_receiver.py').is_file(),'Upload the final JA-SPSSP patch first'
run(sys.executable,'-m','pip','install','-e',REPO)
probe='from watermark_pipeline.benchmark.active_proposal import ALGORITHM,key_fingerprint; assert ALGORITHM=="ja_spssp_v2"; print(key_fingerprint())'
KEY_ID=subprocess.check_output([sys.executable,'-c',probe],cwd=REPO,text=True).strip()[:12]
OUT=WORK/f'JA_SPSSP_Results_{COMMIT[:12]}_s{SEED}_{KEY_ID}';OUT.mkdir(exist_ok=True);(OUT/'git_commit.txt').write_text(COMMIT+'\n')
run(sys.executable,'-m','playwright','install','chromium')
probe='from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n b=p.chromium.launch(headless=True,args=["--no-sandbox"]); page=b.new_page(); page.set_content("<p>probe</p>"); page.screenshot(); b.close()'
if run(sys.executable,'-c',probe,check=False):
    run(sys.executable,'-m','playwright','install','--with-deps','chromium');run(sys.executable,'-c',probe)
test_codes={p:run(sys.executable,'-m','unittest','discover','-s','tests','-p',p,'-v',cwd=REPO,check=False) for p in ('test_ja_pssp.py','test_ja_spssp_release.py','test_cj_baseline_equations.py')}
if RUN_RUNTIME_PILOT:run(sys.executable,'scripts/profile_ja_spssp_runtime.py','--workers',WORKERS,'--output',OUT/'ja_spssp_runtime_pilot.json',cwd=REPO,check=False)
rc=run(sys.executable,'scripts/run_experiments.py','--config','configs/benchmark.json','--mode','fast','--track','all','--methods','all','--proposal-variant','ja_pssp','--reviewer-experiments','--data-dir',DATA,'--output',OUT,'--workers',WORKERS,'--seed',SEED,'--download','--resume','--export-zip',cwd=REPO,check=False)
import pandas as pd
status=read(OUT/'pipeline_status.json');stages=status.get('stages',{})
expected={'normal':31232,'operational':12800,'detection':75000,'low-fpr':14700,'ablation':832,'hyperparameters':2496,'matched':9984,'security':40,'mathematics':5440,'runtime':144,'order-effects':416,'mechanism':48,'source-parameters':4080}
coverage=[]
for stage,n in expected.items():
    r=stages.get(stage,{});c=r.get('coverage',{}) or {};coverage.append({'stage':stage,'expected':n,'planned':c.get('planned'),'complete':c.get('complete'),'failed':c.get('failed'),'pending':c.get('pending'),'pass':r.get('status')=='complete' and c.get('planned')==c.get('complete')==n and c.get('failed')==c.get('pending')==0})
display(pd.DataFrame(coverage)); main_ok=False; audit_code=None; rank1=None;ranking=[];matched_points=None
if (OUT/'all_cases.csv').exists():
    df=pd.read_csv(OUT/'all_cases.csv',low_memory=False);main=df[df.track.isin(['clean','normal','operational'])];main_ok=len(main)==43520 and main.status.eq('complete').all()
    audit_code=run(sys.executable,'scripts/audit_common_inputs.py',OUT/'all_cases.csv','--expected-pairs','64','--output',OUT/'common_input_audit.json',cwd=REPO,check=False)
    good=main[main.status.eq('complete')];r=good[good.track.eq('operational')].groupby('method').agg(cases=('nc','size'),valid_nc=('nc','count'),nc=('nc','mean'),ncc=('ncc','mean'),ber=('ber','mean'),psnr=('clean_psnr','mean')).sort_values('nc',ascending=False).reset_index();display(r);ranking=json.loads(r.to_json(orient='records'))
    if main_ok and audit_code==0 and len(r)==8 and r.cases.eq(1536).all() and r.valid_nc.eq(1536).all():rank1=bool(r.loc[r.method.eq('proposal'),'nc'].iloc[0]>r.loc[~r.method.eq('proposal'),'nc'].max())
if (OUT/'matched_calibration.csv').exists():
    m=pd.read_csv(OUT/'matched_calibration.csv');matched_points=int(m.quality_supported.astype(str).str.lower().eq('true').sum());print('Development matched operating points:',matched_points,'/32');display(m[['target_psnr','method','dev_psnr','dev_clean_ber','quality_supported']])
base_ok=False
if (OUT/'baseline_validation.csv').exists():
    b=pd.read_csv(OUT/'baseline_validation.csv');base_ok=len(b)==64 and b.status.eq('complete').all()
complete=bool(rc==0 and status.get('status')=='complete' and all(x['pass'] for x in coverage) and main_ok and audit_code==0 and base_ok)
summary={'git_commit':COMMIT,'proposal_algorithm':'ja_spssp_v2','key_fingerprint_prefix':KEY_ID,'seed':SEED,'benchmark_exit_code':rc,'test_exit_codes':test_codes,'measurement_complete':complete,'expected_stage_records':sum(expected.values()),'coverage':coverage,'primary_cases_complete':bool(main_ok),'baseline_validation_complete':bool(base_ok),'common_input_audit_exit_code':audit_code,'development_matched_points':matched_points,'proposal_strictly_highest_operational_nc':rank1,'operational_ranking':ranking,'elapsed_hours':(time.monotonic()-START)/3600,'scientific_acceptance_gates':False,'internal_deadline_enabled':False}
(OUT/'kaggle_run_status.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
package=run(sys.executable,'-c','import sys; from pathlib import Path; from watermark_pipeline.benchmark.compact import package_results; package_results(Path(sys.argv[1]))',OUT,cwd=REPO,check=False)
ZIP=OUT.with_suffix('.zip')
if package==0 and ZIP.exists():
    with zipfile.ZipFile(ZIP) as z:assert z.testzip() is None
    display(FileLink(ZIP.name))
print('Resume directory:',OUT,'Complete:',complete,'Highest Operational NC:',rank1)
