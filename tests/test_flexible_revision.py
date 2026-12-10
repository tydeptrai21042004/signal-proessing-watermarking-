"""Regression checks for the flexible operating point and closed-set receiver."""
from unittest.mock import patch
import numpy as np
from watermark_pipeline.benchmark import proposal, baseline_calibration as bc
from watermark_pipeline.benchmark.detection import identify
from watermark_pipeline.benchmark.extended import alternate_public_profile


def test_main_uses_floor_and_feasible_period_selected_on_development():
    hosts=[np.zeros((512,512,3),np.uint8),np.ones((512,512,3),np.uint8)]
    logos=[np.zeros((64,64),np.uint8),np.full((64,64),255,np.uint8)]
    def measure(task,engine=None):
        j,p,*_=task
        md=p['metadata']; d=p['delta'][0]
        if md['target_psnr']==45 and d==14 and md['channel_consensus']:
            return j,1,None
        return j,0,[100.,0.,.2,.3,0.,50.,200.,.8,.7,.99]
    with patch.object(proposal,'fit_units',return_value=[1.]*8),patch.object(proposal,'_calibration_pair',side_effect=measure):
        p=proposal.calibrate(hosts,None,variant='consensus',watermarks=logos,delta_values=(14.,20.))
    assert p.metadata['target_psnr']==45
    assert p.delta[0]==20
    assert p.metadata['validation']['embedding_failures']==0
    assert p.metadata['channel_consensus']
    assert p.metadata['ablation_profiles']['consensus_disabled']['metadata']['channel_consensus'] is False
    assert p.metadata['matched_50']['metadata']['target_psnr']==50
    alt=alternate_public_profile(p)
    np.testing.assert_array_equal(alt.indices,p.indices)
    assert np.all(alt.delta!=p.delta)


def test_identification_separates_presence_ambiguity_and_identity():
    assert identify([.9,.7],.6,.1)==0
    assert identify([.7,.9],.6,.1)==1
    assert identify([.8,.8],.6,0) is None
    assert identify([.8,.79],.6,.02) is None
    assert identify([.55,.4],.6,0) is None
    assert identify([.9,.7],float('inf'),0) is None


def test_main_baseline_calibration_is_not_target_matching():
    x=np.zeros((512,512,3),np.uint8); w=np.zeros((64,64),np.uint8)
    class Method:
        def __init__(self,d): self.d=d
        def embed(self,x,w): return np.full_like(x,self.d),w
        def extract(self,x,k): return k if np.mean(x)==self.d or self.d==2 else np.full_like(k,255)
    class Engine:
        def apply(self,x,c): return np.zeros_like(x),None
    with patch.object(bc,'grid',return_value=[{'delta':1},{'delta':2}]),patch.object(bc,'psnr',side_effect=lambda x,y:45.1 if y[0,0,0]==1 else 48.),patch.object(bc,'apply_normal',side_effect=lambda x,c,s:np.zeros_like(x)),patch('watermark_pipeline.benchmark.runner.make_baseline',side_effect=lambda mid,p:Method(p['delta'])):
        choices,records=bc.tune([x],Engine(),watermarks=[w])
    assert len(records)==14
    assert all(r['parameters']['delta']==2 for r in choices[str(bc.MAIN_TARGET)].values())
    assert all(r['selection_policy']=='flexible_quality_floor' for r in choices[str(bc.MAIN_TARGET)].values())
