"""Post-run completeness audit. This checks evidence availability, not scientific validity."""
from collections import Counter
from pathlib import Path
import json, csv
from .sources import SOURCES
from .fast_runtime import atomic_json

REQUIRED_STAGES = ('normal','operational','diagnostics','detection','low-fpr','ablation',
                   'hyperparameters','matched','security','mathematics','runtime','baseline-validation','report')

def audit_results(out):
    out=Path(out); checks=[]
    def check(name, passed, detail):
        checks.append(dict(check=name, passed=bool(passed), detail=str(detail)))
    def read(name):
        p=out/name
        return json.loads(p.read_text()) if p.is_file() else {}
    status=read('pipeline_status.json'); cfg=read('fast_config.json'); manifest=read('dataset_manifest.json')
    check('expanded_protocol',cfg.get('mode')=='fast',cfg.get('mode','missing'))
    for stage in REQUIRED_STAGES:
        r=status.get('stages',{}).get(stage,{})
        c=r.get('coverage',{})
        # Terminal failures are valid measurements, but they do not count as successful cases.
        terminal=bool(c) and c.get('planned',0)>0 and c.get('pending')==0 and c.get('complete',0)+c.get('failed',0)==c.get('planned')
        check('stage:'+stage,r.get('status')=='complete' or terminal, f"{r.get('status','missing')}; coverage={c}")
    hosts=manifest.get('hosts',[]); counts=Counter(h.get('split') for h in hosts)
    check('dataset_split_sizes',counts=={'test':32,'development':20,'negative_calibration':1100,'negative_test':3800},dict(counts))
    hashes=[h.get('pixel_sha256') for h in hosts]
    check('host_pixel_disjointness',bool(hashes) and None not in hashes and len(hashes)==len(set(hashes)),f'{len(set(hashes))}/{len(hashes)} distinct pixel hashes')
    path=out/'coverage.csv'; rows=list(csv.DictReader(path.open())) if path.is_file() else []
    for method in ['proposal',*SOURCES]:
        for track,expected in [('clean',64),('normal',3840),('operational',1536)]:
            q=[r for r in rows if r['method']==method and r['track']==track]
            n=sum(int(r['expected']) for r in q); done=sum(int(r['complete']) for r in q); fail=sum(int(r['failed']) for r in q)
            check(f'main:{method}:{track}',n==expected and done+fail==expected,f'{done} successful, {fail} failed, {n} planned; expected {expected}')
    p=out/'baseline_validation.csv'; b=list(csv.DictReader(p.open())) if p.is_file() else []
    check('baseline_source_coverage',set(r.get('method') for r in b)==set(SOURCES),'Seven distinct paper adapters required')
    check('native_reproduction_verified',bool(b) and all(str(r.get('paper_reproduction_verified')).lower()=='true' for r in b),'Paper-guided execution is not native-paper reproduction')
    p=out/'low_fpr/detection_results.csv'; d=list(csv.DictReader(p.open())) if p.is_file() else []
    stringent=[r for r in d if float(r['target_fpr'])==.001]
    check('low_fpr_sample_coverage',len(stringent)==12 and all(int(r['calibration_n'])==1100 and int(r['negative_n'])==3800 for r in stringent),f'{len(stringent)}/12 condition/reference results at 0.1%')
    check('low_fpr_confidence_target',bool(stringent) and all(str(r['ci_upper_below_target']).lower()=='true' for r in stringent),'Check measured upper confidence bounds; not an assumed result')
    # Distinguish completeness from claims about correctness or dominance.
    report={'checks':checks,'checks_passed':sum(r['passed'] for r in checks),'checks_total':len(checks),
            'all_checks_passed':all(r['passed'] for r in checks),
            'interpretation':'Evidence audit only. Failed cases must remain in denominators. Passing does not certify novelty, superiority or manuscript readiness.'}
    out.mkdir(parents=True,exist_ok=True); atomic_json(out/'release_audit.json',report)
    with (out/'release_audit.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['check','passed','detail']); w.writeheader(); w.writerows(checks)
    return report
