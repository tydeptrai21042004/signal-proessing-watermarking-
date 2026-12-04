from pathlib import Path
import tempfile,json
from watermark_pipeline.benchmark.data import prepare,host_image
from watermark_pipeline.benchmark.proposal import calibrate
from watermark_pipeline.benchmark.workflows import Engine
from watermark_pipeline.benchmark.runner import run,run_detection,ablations
from watermark_pipeline.benchmark.reviewer import evidence_map
from watermark_pipeline.benchmark.fast_runtime import SENSITIVITY_IDS
root=Path.cwd()
with tempfile.TemporaryDirectory() as td:
    d=Path(td); out=d/'out'; m=prepare(root,d/'data')
    dev=[host_image(h['path']) for h in m['hosts'] if h['split']=='development']
    with Engine() as e: p=calibrate(dev,e,delta_values=(14.,))
    vs=ablations(p); assert set(vs)=={'proposal','A01_fixed_reference','A02_radial_reference','A03_point_coset','A04_guarded_qim','A05_single_attack_calibration'}
    print('Calibrated profiles:', list(vs),flush=True)
    # Main benchmark real image; use two methods and three actual operations.
    s=run(root,m,p,out,['proposal','dc_dm'],'all',max_hosts=1,condition_ids={'clean','N02','R02'}); s.db.close()
    print('Main progress',json.loads((out/'progress_all.json').read_text()),flush=True)
    run_detection(root,m,p,out,['proposal','dc_dm'],condition_ids={'clean','N02','R02'},negative_limit=1)
    run_detection(root,m,p,out,['proposal'],condition_ids={'clean','N02','R02'},report_dir=out/'low_fpr')
    assert (out/'low_fpr/detection_results.csv').exists()
    print('Low-FPR local progress',json.loads((out/'low_fpr/progress_detection.json').read_text()),flush=True)
    a=run(root,m,p,out/'ablation',[], 'ablation',max_hosts=1,variants=vs,condition_ids={'clean','N02','R02'}); print('Control parameters', [(k,float(v.profile.delta[0])) for k,v in vs.items()],flush=True)
    frame=a.frame(); print('Errors', frame[frame.status=='failed'][['method','error']].drop_duplicates().to_dict('records') if (frame.status=='failed').any() else [],flush=True); a.db.close()
    print('Ablation progress',json.loads((out/'ablation/progress_ablation.json').read_text()),flush=True)
    evidence_map(out); assert (out/'reviewer_evidence.csv').exists()
    print('Reviewer track integration completed; this is a local pilot, not a population FPR test.',flush=True)
