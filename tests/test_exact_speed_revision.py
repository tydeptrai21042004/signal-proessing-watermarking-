import itertools, unittest
import numpy as np
from scipy.fft import rfft2
from watermark_pipeline.benchmark import proposal as p
from watermark_pipeline.benchmark.integer_projection import cost,marginal_cost

class ExactSpeedTests(unittest.TestCase):
    def test_integer_marginal_exhaustive(self):
        for a,b,c in itertools.product(range(10),repeat=3):
            for s in range(1,a+b+c+1):
                self.assertEqual(marginal_cost(s,a,b,c),cost(s,a,b,c)-cost(s-1,a,b,c))
    def test_partial_fourier_decoder(self):
        rng=np.random.default_rng(42)
        profile=p.Profile(p._CARRIERS,14,3.5,3.5,dict(chart='bandwise',band_units=[1.]*8,objective='fixed'))
        m=p.Proposal(profile)
        for x in [rng.integers(0,256,(512,512,3),dtype=np.uint8),np.zeros((512,512,3),np.uint8),np.full((512,512,3),127,np.uint8)]:
            f=rfft2((x[...,0].astype(np.uint16)+x[...,1]+x[...,2]).astype(np.float32),norm='ortho',workers=1)
            if np.any(p.raw_bands(f)/profile._band_units<=2e-10): z=m.observe_exact(x)
            else:
                z=abs(f[profile._index_tuple])/p.scales(f,profile); q=z/profile.delta
                if np.any(abs(q-np.floor(q)-.5)<(2e-6+2e-7*abs(q))):z=m.observe_exact(x)
            np.testing.assert_array_equal(m.extract(x),m.decode_coordinates(z))
