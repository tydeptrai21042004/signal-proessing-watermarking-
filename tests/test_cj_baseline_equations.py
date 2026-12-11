import unittest
import numpy as np
from scipy.linalg import hessenberg
from watermark_pipeline.benchmark.runner import methods, make_baseline, profile_identity
from watermark_pipeline.benchmark.active_proposal import Profile, Proposal
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.recent_baselines import a2_nearest, canonical_label, hahn_basis, hahn_targets, hahn_bits
from watermark_pipeline.benchmark.literature_baselines import _decompose,_reconstruct,difference_bits,difference_targets,pn_correlation
from watermark_pipeline.baselines.methods.hess_nha2023 import _embed_update_h22,_extract_bit_h22
class EquationTests(unittest.TestCase):
    def test_registry(self):
        m=methods(FAST_METHODS,Profile());self.assertEqual(len(m),8); self.assertEqual([k for k,v in m.items() if isinstance(v,Proposal)],['proposal']); self.assertNotEqual(profile_identity(Profile()),profile_identity(Profile(registration=False)))
    def test_lattice(self):
        z=np.random.default_rng(42).uniform(-40,40,(100,2));delta=8.; G=delta*np.array([[1,0],[.5,np.sqrt(3)/2]])
        grid=np.array([(i,j) for i in range(-20,21) for j in range(-20,21)])@G
        c,_=a2_nearest(z,delta);np.testing.assert_allclose(((c-z)**2).sum(1),((z[:,None]-grid)**2).sum(2).min(1))
        np.testing.assert_array_equal(canonical_label(np.array([2,0,1,3]),np.arange(4)),[2,0,1,3])
    def test_hahn(self):
        q=hahn_basis();np.testing.assert_allclose(q@q.T,np.eye(8),atol=1e-8)
        z=np.linspace(-500,500,10001);b=np.arange(len(z))%2;np.testing.assert_array_equal(hahn_bits(hahn_targets(z,b,45),45),b)
    def test_hessenberg(self):
        for z in np.linspace(-180,180,721):
            for b in (0,1):self.assertEqual(_extract_bit_h22(_embed_update_h22(z,b,65,3.2)[0],65)[0],b)
        x=np.random.default_rng(7).normal(size=(4,4));h,q=hessenberg(x,calc_q=True);np.testing.assert_allclose(q@h@q.T,x,atol=1e-12)
    def test_wavelet_and_companding(self):
        x=np.random.default_rng(1).normal(size=(3,32,32));np.testing.assert_allclose(_reconstruct(_decompose(x)),x,atol=1e-10)
        m=make_baseline('entropy_lqim2018'); z=np.linspace(0,200,200);c=m._compand(z);np.testing.assert_allclose(m.scale/m.mu*np.expm1(np.log1p(m.mu)*c),z,atol=1e-10)
    def test_interblock_and_pn(self):
        z=np.linspace(-180,180,1001);b=np.arange(len(z))%2;np.testing.assert_array_equal(difference_bits(difference_targets(z,b,40,14,np.full_like(z,.7)),40),b)
        pn=np.array([[1,-1,1,-1],[1,1,-1,-1]]);np.testing.assert_allclose(pn_correlation(3*pn+9,pn),np.eye(2),atol=1e-12)
    def test_dc_coset(self):
        m=make_baseline('dc_dm');z=np.linspace(-300,300,4096);b=np.arange(4096)%2;c=m.dither+m.delta*(b+2*np.rint(((z-m.dither)/m.delta-b)/2)); y=z+m.alpha*(c-z);np.testing.assert_array_equal(np.rint((y-m.dither)/m.delta).astype(int)%2,b)
if __name__=='__main__':unittest.main()
