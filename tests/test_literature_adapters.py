"""Equation-level and image-interface checks for paper-guided comparators."""
import unittest
import numpy as np
from pathlib import Path
from watermark_pipeline.benchmark.literature_baselines import _decompose,_reconstruct,difference_bits,difference_targets,EntropyLQIM,InterblockDCT,HamidiDFTDCT
from watermark_pipeline.benchmark.proposal import balanced,Proposal,Profile,fit_units,_CARRIERS,rgb_sse
from watermark_pipeline.benchmark.optimization import energy_budget,optimal_quadratic_margins
from watermark_pipeline.benchmark.data import host_image
from watermark_pipeline.benchmark.attacks import apply_normal,normal60
ROOT=Path(__file__).resolve().parents[1]
class LiteratureTests(unittest.TestCase):
    def test_wavelet_inverse(self):
        x=np.random.default_rng(42).normal(size=(4,32,32)); np.testing.assert_allclose(_reconstruct(_decompose(x)),x,atol=1e-10)
    def test_difference_regions(self):
        z=np.linspace(-200,200,4001); b=np.arange(z.size)%2; u=difference_targets(z,b,40,14,np.full(z.shape,1.)); np.testing.assert_array_equal(difference_bits(u,40),b)
    def test_pn_and_adjacency(self):
        m=HamidiDFTDCT(); n=InterblockDCT(); self.assertEqual(len(np.unique(n.neighbor)),4096); self.assertTrue(np.all(n.neighbor!=np.arange(4096)))
        for a in m.pn: np.testing.assert_array_equal(a@a.T,8*np.eye(2)); np.testing.assert_array_equal(a.sum(axis=1),[0,0])
    def test_image_interface(self):
        x=host_image(ROOT/'data/host/pepper.bmp'); w=balanced(42)
        for m in (EntropyLQIM(),InterblockDCT(),HamidiDFTDCT()):
            y,k=m.embed(x,w); self.assertEqual(y.dtype,np.uint8); self.assertEqual(y.shape,x.shape); self.assertIsNotNone(k) if isinstance(m,EntropyLQIM) else self.assertIsNone(k)
            for z in (y,apply_normal(y,normal60()[1])):
                pred=m.extract(z,k); self.assertEqual(pred.shape,w.shape); self.assertTrue(set(np.unique(pred))<={0,255})
    def test_integer_audit(self):
        xs=[host_image(ROOT/f'data/host/{n}.bmp') for n in ['airplane','house','pepper']]; d=14.
        p=Profile(_CARRIERS,d,d/4,d/4,dict(chart='bandwise',band_units=fit_units(xs),objective='geometric_mean',budget_fraction=.7,target_psnr=50.2)); m=Proposal(p)
        for i,x in enumerate(xs):
            w=balanced(i); y,_=m.embed(x,w); actual=int(np.sum((x.astype(np.int32)-y)**2,dtype=np.int64)); self.assertEqual(rgb_sse(x,y),actual); self.assertLessEqual(actual,energy_budget(50.2)); self.assertEqual(m.last_audit['realized_clean_errors'],np.count_nonzero(m.extract(y)!=w)); self.assertLessEqual(m.last_audit['realized_clean_errors'],m.last_audit['initial_clean_errors'])
    def test_quadratic_budget(self):
        rng=np.random.default_rng(42); t=rng.uniform(-6,6,100); w=rng.uniform(.1,2,100); lo=np.maximum(t,1e-8); budget=np.dot(w,(lo-t)**2)+100; m,ok=optimal_quadratic_margins(t,w,budget,6); self.assertTrue(ok); self.assertLessEqual(np.dot(w,(m-t)**2),budget+1e-9); self.assertTrue(np.all(m>=lo))
if __name__=='__main__': unittest.main()
