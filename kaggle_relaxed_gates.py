# Paste this entire file into one Kaggle Python cell after uploading the patch.
import os, sys, json, csv, subprocess, zipfile
from pathlib import Path
from IPython.display import display, FileLink
WORK = Path('/kaggle/working')
REPO = WORK / 'signal-proessing-watermarking-'
DATA = WORK / 'PSSP_benchmark_data'
GITHUB = 'https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git'
os.environ.update(PYTHONUNBUFFERED='1', PSSP_NUM_THREADS='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MPLBACKEND='Agg')
os.environ.pop('PSSP_GATE_POLICY',None)
os.environ.pop('PSSP_DEADLINE',None)
def run(*args, check=True, cwd=None):
    cmd=list(map(str,args)); print('>>>', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, check=check, cwd=cwd)
if not (REPO/'.git').exists():
    run('git','clone','--branch','main',GITHUB,REPO)
else:
    run('git','checkout','main',cwd=REPO)
    run('git','pull','--ff-only','origin','main',cwd=REPO)
commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
assert (REPO/'tests/test_measurement_revision.py').exists(), 'Upload the measurement revision to GitHub first.'
OUT=WORK/f'PSSP_Measurement_Results_{commit[:12]}'
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'git_commit.txt').write_text(commit+'\n')
run(sys.executable,'-m','pip','install','-e',REPO)
run(sys.executable,'-m','unittest','discover','-s','tests','-p','test_relaxed_gates.py','-v',cwd=REPO)
run(sys.executable,'-m','playwright','install','chromium')
probe='from playwright.sync_api import sync_playwright\nwith sync_playwright() as p:\n b=p.chromium.launch(headless=True,args=["--no-sandbox"]); b.close()'
if run(sys.executable,'-c',probe,check=False).returncode:
    run(sys.executable,'-m','playwright','install','--with-deps','chromium')
    run(sys.executable,'-c',probe)
# Fast is the repository's complete publication protocol, not smoke/pilot.
# No case limit, internal deadline, or quality gate is supplied.
rc=run(sys.executable,'scripts/run_experiments.py','--config','configs/benchmark.json','--mode','fast','--track','all','--methods','all','--proposal-variant','consensus','--reviewer-experiments','--data-dir',DATA,'--output',OUT,'--workers','auto','--seed','42','--download','--resume','--export-zip',check=False,cwd=REPO)
certificate_code=audit_code=None
measured=certified=attempted=None
cert_csv=OUT/'certified_embeddings.csv'
if (DATA/'manifest.json').exists() and (OUT/'public_profile.json').exists():
    certificate_code=run(sys.executable,'scripts/check_certified_embeddings.py','--manifest',DATA/'manifest.json','--profile',OUT/'public_profile.json','--output',cert_csv,'--workers',min(4,os.cpu_count() or 1),check=False,cwd=REPO).returncode
    if cert_csv.exists():
        with cert_csv.open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        attempted=len(rows)
        measured=sum(r['measurement_status']=='complete' for r in rows)
        certified=sum(r['integer_certified'].lower()=='true' for r in rows)
        print(f'Independent measurements: {measured}/{attempted}; certified: {certified}/{attempted}')
if (OUT/'all_cases.csv').exists():
    audit_code=run(sys.executable,'scripts/audit_common_inputs.py',OUT/'all_cases.csv','--expected-pairs','64','--output',OUT/'common_input_audit.json',check=False,cwd=REPO).returncode
status=json.loads((OUT/'pipeline_status.json').read_text()) if (OUT/'pipeline_status.json').exists() else {}
for name,stage in status.get('stages',{}).items():
    print(name,stage.get('status'),stage.get('coverage',{}))
import pandas as pd
main_rows=main_complete=None
if (OUT/'all_cases.csv').exists():
    df=pd.read_csv(OUT/'all_cases.csv',usecols=['status'])
    main_rows=len(df); main_complete=int(df.status.eq('complete').sum())
summary={'git_commit':commit,'benchmark_exit_code':rc.returncode,'pipeline_status':status.get('status','missing'),'main_rows':main_rows,'main_complete':main_complete,'expected_main_rows':43520,'certificate_execution_exit_code':certificate_code,'common_input_audit_exit_code':audit_code,'measured_embedding_pairs':measured,'certified_embedding_pairs':certified,'attempted_embedding_pairs':attempted,'expected_embedding_pairs':64,'internal_deadline_enabled':False,'measurement_policy':'unconditional'}
(OUT/'kaggle_run_status.json').write_text(json.dumps(summary,indent=2))
# Export again to include independent audit, certificate and provenance.
run(sys.executable,'-c','import sys; from pathlib import Path; from watermark_pipeline.benchmark.compact import package_results; package_results(Path(sys.argv[1]))',OUT,cwd=REPO)
archive=OUT.with_suffix('.zip')
with zipfile.ZipFile(archive) as z: assert z.testzip() is None
print(json.dumps(summary,indent=2))
complete=(rc.returncode==0 and status.get('status')=='complete' and main_rows==main_complete==43520 and measured==attempted==64 and certificate_code==0 and audit_code==0)
print('Measurement completion:', 'PASS' if complete else 'INCOMPLETE — inspect real errors')
print('Independent certification:', 'PASS' if certified==attempted==64 else 'NOT FULLY CERTIFIED')
display(FileLink(str(archive)))
