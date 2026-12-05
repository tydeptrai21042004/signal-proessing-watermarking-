import unittest
from pathlib import Path
import numpy as np
from watermark_pipeline.benchmark.joint_feasibility import _project_band,spectral_project
from watermark_pipeline.benchmark.proposal import Profile, _BAND_REFS, scales, parity, project, spectrum, balanced
ROOT=Path(__file__).resolve().parents[1]
class JointFeasibilityTests(unittest.TestCase):
    def test_floor_positive(self):
        x,y,a=_project_band(np.zeros(3),np.zeros(5),np.array([0.,1.,3.]),np.array([.5,2.,4.]),2.,.1)
        self.assertAlmostEqual(a,.1); self.assertAlmostEqual(y.mean()/2.,a)
        np.testing.assert_allclose(x,a*np.array([0.,1.,3.]))
    def test_free_frequencies_preserved_and_parity(self):
        p=Profile.load(ROOT/'validation/revision/reference_profile.json'); rng=np.random.default_rng(44); s=spectrum(rng.integers(0,256,(512,512,3),dtype=np.uint8)); bits=(balanced(42).ravel()>0); g=.2*p.delta
        t=project(abs(s[p._index_tuple])/scales(s,p),bits,p.delta,g,g); centres=np.floor(t/p.delta+.5)*p.delta
        y=spectral_project(s,p,centres,g,np.full(8,.04),np.ones_like(s)); mask=np.ones(s.shape,bool);mask[p._index_tuple]=False
        for r in _BAND_REFS:mask[r]=False
        np.testing.assert_array_equal(y[mask],s[mask]); np.testing.assert_array_equal(parity(abs(y[p._index_tuple])/scales(y,p),p.delta),bits)
if __name__=='__main__':unittest.main()
