# Kaggle execution

Enable Internet in the notebook settings. Apply the patch to your existing repository and upload the resulting source tree to GitHub, preserving its source tree. Use a fresh working directory for a new source identity. The following single Python cell clones the repository, installs dependencies, runs the complete fast protocol and prints the actual result archive path if one exists. It never treats an incomplete run as a success.

```python
import os, subprocess, sys
from pathlib import Path

repo = Path('/kaggle/working/pssp-research')
url = 'https://github.com/tydeptrai21042004/signal-proessing-watermarking-.git'
if not repo.exists():
    subprocess.run(['git', 'clone', '--depth', '1', url, str(repo)], check=True)
else:
    print('Reusing existing checkout for reproducible resume:', repo)

result = subprocess.run(['bash', 'scripts/run_all.sh', '--config', 'configs/benchmark.json'], cwd=repo)
print('Runner exit code:', result.returncode)
for p in sorted(repo.glob('benchmark_results*.zip')):
    print('Result archive:', p)
if result.returncode:
    print('Inspect pipeline_status.json, release_audit.json and failure records; do not report incomplete tracks as completed.')
```

The 11-hour compute budget starts after dependency/browser installation. Archive downloads need sufficient disk space and network access. Keep the checkout, dataset directory and result directory unchanged to resume the same experiment. If you change the code or configuration, use a fresh output directory. A GPU is not required. No external service measurements or paper reproduction certificates are generated automatically.
