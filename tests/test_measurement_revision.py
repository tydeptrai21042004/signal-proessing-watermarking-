"""Regression tests of the unconditional measurement policy."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from watermark_pipeline.benchmark.proposal import Proposal, Profile, _CARRIERS, fit_units, gate_policy
from watermark_pipeline.benchmark.data import host_image, payloads, sha
from watermark_pipeline.benchmark.workflows import pixel_hash
from watermark_pipeline.benchmark.runner import ablations, profile_identity
from scripts.check_certified_embeddings import check
from watermark_pipeline.benchmark.optimization import energy_budget

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('name',['lenna.bmp','baboon.bmp'])
def test_actual_bundled_images(name,monkeypatch):
    monkeypatch.setenv('PSSP_GATE_POLICY','strict')
    x=host_image(ROOT/'data/host'/name)
    p=Profile(_CARRIERS,18,4.5,4.5,dict(chart='bandwise',band_units=fit_units([x]),objective='geometric_mean',budget_fraction=.7,target_psnr=100.,projection_geometry='conic',integer_correction=False,direct_repair=False,joint_feasibility=False))
    for label,w in payloads(ROOT):
        m=Proposal(p); y,_=m.embed(x,w)
        a=m.last_audit
        assert y.shape==x.shape and y.dtype==np.uint8
        assert a['actual_clean_errors']==np.count_nonzero(m.extract(y)!=w)
        assert a['image_generated'] and not a['integer_certified']
        assert not a['direct_repair'] and not a['joint_feasibility']
        assert gate_policy()=='relaxed'
    label,w=payloads(ROOT)[0]; path=ROOT/'data/host'/name
    row=check((dict(id=name,path=str(path),sha256=sha(path),pixel_sha256=pixel_hash(x)),label,w,p.as_dict()))
    assert row['measurement_status']=='complete' and row['status']=='not_certified' and not row['integer_certified']

def test_ablation_never_reenables_repair():
    x=host_image(ROOT/'data/host/lenna.bmp')
    p=Profile(_CARRIERS,18,4.5,4.5,dict(chart='bandwise',band_units=fit_units([x]),objective='geometric_mean',budget_fraction=.7,target_psnr=45.,projection_geometry='conic',integer_correction=True,direct_repair=True,joint_feasibility=True))
    p.metadata['ablation_profiles']={'integer_repair_disabled':p.as_dict()}
    q=ablations(p)['A06_integer_repair_disabled'].profile
    assert not any(q.metadata[k] for k in ['integer_correction','direct_repair','joint_feasibility'])
    assert p.metadata['joint_feasibility']
    q.metadata['measurement_target']='matched'
    assert profile_identity(q)['measurement_target']=='matched'

def test_joint_repair_is_still_called(monkeypatch):
    x=host_image(ROOT/'data/host/lenna.bmp'); _,w=payloads(ROOT)[0]
    p=Profile(_CARRIERS,18,4.5,4.5,dict(chart='bandwise',band_units=fit_units([x]),objective='geometric_mean',budget_fraction=.7,target_psnr=100.,projection_geometry='conic',integer_correction=True,direct_repair=True,joint_feasibility=True))
    m=Proposal(p)
    from watermark_pipeline.benchmark.proposal import InfeasibleEmbedding
    monkeypatch.setenv('PSSP_GATE_POLICY','relaxed')
    with patch.object(m,'targets',side_effect=InfeasibleEmbedding('forced infeasibility')),patch('watermark_pipeline.benchmark.direct_repair.repair',return_value=None),patch('watermark_pipeline.benchmark.joint_feasibility.repair',return_value=None) as joint:
        y,_=m.embed(x,w)
    joint.assert_called_once()
    assert y.dtype==np.uint8 and m.last_audit['image_generated']
