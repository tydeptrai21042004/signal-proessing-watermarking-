# One Kaggle cell — run AFTER the benchmark; does not rerun experiments.
# First upload the patch to GitHub. Internet ON. CPU is sufficient.
import os, sys, subprocess, shutil
from pathlib import Path
from IPython.display import display, FileLink

WORK=Path('/kaggle/working')
RUN='JA_SPSSP_Parquet_Results_188cf1a9d667_s42_adf22690a3bf'
SOURCE=WORK/RUN
if not SOURCE.is_dir(): SOURCE=WORK/(RUN+'.zip')
assert SOURCE.exists(), 'Set SOURCE to the completed result directory or original exported ZIP (including /kaggle/input if needed).'

# Keep the original benchmark checkout untouched. Fetch exporter separately.
EXPORTER=WORK/'JA_SPSSP_paper_export_tools'
if EXPORTER.exists(): shutil.rmtree(EXPORTER)
subprocess.run(['git','clone','--depth','1','--branch','main','https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git',str(EXPORTER)],check=True)
ORIGINAL_REPO=WORK/'JA_SPSSP_checkout'
if not ORIGINAL_REPO.is_dir(): ORIGINAL_REPO=EXPORTER
assert (EXPORTER/'paper_export.py').is_file(), 'Upload the paper-export patch to GitHub first.'
# The prior session already has the Python dependencies. No dataset acquisition.
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name]='1'
try:
    from kaggle_secrets import UserSecretsClient
    key=UserSecretsClient().get_secret('PSSP_SECRET_KEY_HEX')
    if key: os.environ['PSSP_SECRET_KEY_HEX']=key
except Exception: pass
ZIP=WORK/(RUN+'_PAPER.zip')
subprocess.run([sys.executable,str(EXPORTER/'paper_export.py'),str(SOURCE),'--repo',str(ORIGINAL_REPO),'--output',str(ZIP),'--examples','3'],check=True)
os.chdir(WORK)
print(f'Paper-only ZIP: {ZIP.stat().st_size/1024**2:.2f} MiB')
display(FileLink(ZIP.name))
