# Paste this entire file into one Kaggle Python cell after uploading the patch.
import os, sys, json, subprocess, time
from pathlib import Path
from IPython.display import display, FileLink
import pandas as pd
START = time.monotonic()
REPO = Path('/kaggle/working/pssp-research')
GITHUB = 'https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git'
os.environ.update(PSSP_GATE_POLICY='relaxed', PYTHONUNBUFFERED='1', PSSP_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MPLBACKEND='Agg')
def run(*args, check=True):
    print('>>>', ' '.join(map(str,args)), flush=True)
    return subprocess.run(list(map(str,args)), check=check)
if not REPO.exists():
    run('git','clone','--depth','1',GITHUB,REPO)
os.chdir(REPO)
run('git','pull','--ff-only')
commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert 'actual_clean_ber=errors/L' in Path('watermark_pipeline/benchmark/proposal.py').read_text(), 'Upload the cumulative completion patch to GitHub first.'
run(sys.executable,'-m','pip','install','-e','.')
run(sys.executable,'-m','unittest','discover','-s','tests','-p','test_relaxed_gates.py','-v')
DATA=REPO/'benchmark_data_fast'
OUT=REPO/f'benchmark_results_relaxed_{commit[:12]}'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'git_commit.txt').write_text(commit+'\n')
run(sys.executable,'-m','playwright','install','chromium')
probe='from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n b=p.chromium.launch(headless=True,args=["--no-sandbox"]); b.close()'
if run(sys.executable,'-c',probe,check=False).returncode:
    run(sys.executable,'-m','playwright','install','--with-deps','chromium')
    run(sys.executable,'-c',probe)
remaining=11-(time.monotonic()-START)/3600
if remaining<=0: raise RuntimeError('Time budget exhausted in setup')
# Regression quality failures are measured, not used as abort conditions.
rc=run(sys.executable,'scripts/run_experiments.py','--config','configs/benchmark.json','--mode','fast','--track','all','--methods','all','--data-dir',DATA,'--output',OUT,'--seed','42','--workers','auto','--time-budget-hours',str(remaining),'--download','--resume','--export-zip',check=False)
print('Execution exit code:',rc.returncode)
for name in ['pipeline_status.json','math_certificate.json','release_audit.json']:
    p=OUT/name
    if p.exists(): print(name, json.dumps(json.loads(p.read_text()),indent=2))
for name in ['embedding_regression.csv','historical_embedding_regression.csv','summary.csv','coverage.csv','ablation/summary.csv','hyperparameters/summary.csv','distortion_matched.csv']:
    p=OUT/name
    if p.exists():
        d=pd.read_csv(p,low_memory=False)
        print(name, 'rows:',len(d)); display(d)
        if 'integer_certified' in d and 'regression' in name:
            print('Images returned:',d.status.eq('complete').sum(),'/',len(d))
            print('Exact clean recovery:',d.clean_exact.astype(str).str.lower().eq('true').sum(),'/',len(d))
            print('PSNR target met:',d.requested_psnr_met.astype(str).str.lower().eq('true').sum(),'/',len(d))
            print('Certified:',d.integer_certified.astype(str).str.lower().eq('true').sum(),'/',len(d))
archive=OUT.with_suffix('.zip')
if archive.exists(): display(FileLink(str(archive)))
if rc.returncode: print('Real execution errors or incomplete stages remain. Inspect pipeline_status.json.')
else: print('Execution completed. Quality/certification checks are separate; see release_audit.json.')
