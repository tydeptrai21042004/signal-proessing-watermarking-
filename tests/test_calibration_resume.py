import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from watermark_pipeline.benchmark import proposal
from watermark_pipeline.benchmark import baseline_calibration as bc


def test_proposal_resume_preserves_completed_pair_and_full_selection():
    hosts=[np.zeros((512,512,3),np.uint8),np.ones((512,512,3),np.uint8)]
    wm=[np.zeros((64,64),np.uint8),np.full((64,64),255,np.uint8)]
    count=[0]
    row=[100.,0.,.2,.3,0.,50.,200.,.8,.7,.99]
    def interrupted(task,engine=None):
        count[0]+=1
        if count[0]==2: raise TimeoutError('simulated deadline')
        return task[0],0,row
    def completed(task,engine=None): return task[0],0,row
    with tempfile.TemporaryDirectory() as d, patch.object(proposal,'fit_units',return_value=[1.]*8):
        kw=dict(variant='consensus',watermarks=wm,checkpoint_dir=d)
        with patch.object(proposal,'_calibration_pair',side_effect=interrupted):
            with pytest.raises(TimeoutError): proposal.calibrate(hosts,None,**kw)
        assert len(list(Path(d).rglob('*.json')))==1
        with patch.object(proposal,'_calibration_pair',side_effect=completed) as f:
            resumed=proposal.calibrate(hosts,None,**kw)
            assert f.call_count>0
        with patch.object(proposal,'_calibration_pair',side_effect=AssertionError('unexpected recomputation')):
            repeated=proposal.calibrate(hosts,None,**kw)
        assert resumed.as_dict()==repeated.as_dict()
        with patch.object(proposal,'_calibration_pair',side_effect=completed):
            uncached=proposal.calibrate(hosts,None,variant='consensus',watermarks=wm)
        assert resumed.as_dict()==uncached.as_dict()


def test_baseline_reuses_completed_methods():
    hosts=[np.zeros((512,512,3),np.uint8)]
    wm=[np.zeros((64,64),np.uint8),np.full((64,64),255,np.uint8)]
    class Dummy:
        def embed(self,x,w): return x,w
        def extract(self,x,k): return k
    class Engine:
        def apply(self,x,c): return x,None
    with tempfile.TemporaryDirectory() as d, patch.object(bc,'grid',return_value=[{'delta':1}]), patch.object(bc,'psnr',return_value=50.2), patch.object(bc,'apply_normal',side_effect=lambda x,c,s:x):
        with patch('watermark_pipeline.benchmark.runner.make_baseline',return_value=Dummy()) as f:
            a=bc.tune(hosts,Engine(),watermarks=wm,checkpoint_dir=d)
            assert f.call_count==7
        with patch('watermark_pipeline.benchmark.runner.make_baseline',side_effect=AssertionError('unexpected recomputation')):
            b=bc.tune(hosts,Engine(),watermarks=wm,checkpoint_dir=d)
        assert a==b


def test_legacy_deadline_is_ignored_in_spawn_worker(monkeypatch):
    import multiprocessing as mp
    from watermark_pipeline.benchmark.fast_runtime import deadline_reached
    monkeypatch.setenv('PSSP_DEADLINE','0')
    with mp.get_context('spawn').Pool(2) as pool:
        assert pool.apply_async(deadline_reached).get(timeout=30) is False
