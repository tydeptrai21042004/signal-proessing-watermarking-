import json, os, sys, zipfile
from pathlib import Path
from scripts.run_protocol import launch
from watermark_pipeline.benchmark.fast_runtime import deadline_reached
from watermark_pipeline.benchmark.compact import package_results


def test_expired_environment_does_not_interrupt_child(monkeypatch):
    monkeypatch.setenv('PSSP_DEADLINE','0')
    assert deadline_reached() is False
    state,rc=launch([sys.executable,'-c',"import os,time; assert 'PSSP_DEADLINE' not in os.environ; time.sleep(.05)"],dict(os.environ))
    assert (state,rc)==('finished',0)


def test_real_child_failure_is_not_hidden():
    assert launch([sys.executable,'-c','raise SystemExit(7)'],dict(os.environ))==('failed',7)


def test_export_ignores_expired_legacy_deadline(tmp_path):
    out=tmp_path/'results'; out.mkdir()
    (out/'summary.csv').write_text('method,nc\nproposal,0.9\n')
    (out/'pipeline_status.json').write_text(json.dumps({'status':'complete'}))
    archive,omitted=package_results(out,deadline=0)
    assert omitted==[]
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert 'results/summary.csv' in z.namelist()
        assert json.loads(z.read('results/pipeline_status.json'))['status']=='complete'
        assert json.loads(z.read('results/archive_status.json'))['omitted_due_to_deadline']==[]
