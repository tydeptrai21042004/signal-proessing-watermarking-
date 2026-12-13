import unittest
from pathlib import Path
import numpy as np
from watermark_pipeline.benchmark.active_proposal import Profile,Proposal
from watermark_pipeline.benchmark.ja_pssp import JourneyProjection, PERIODS
from watermark_pipeline.benchmark.runner import methods,receiver_image,profile_identity,ablations
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.data import host_image,payloads
from watermark_pipeline.benchmark.workflows import Engine,operational24
from watermark_pipeline.shared.metrics import psnr,ber
ROOT=Path(__file__).resolve().parents[1]
class JATests(unittest.TestCase):
    def test_profile(self):
        p=Profile();self.assertEqual(p.core.period,PERIODS)
        self.assertEqual(Profile(**p.as_dict()).as_dict(),p.as_dict())
        self.assertEqual(len({str(profile_identity(v.profile)) for v in ablations(p).values()}),4)
        reg=methods(FAST_METHODS,p);self.assertEqual([k for k,v in reg.items() if isinstance(v,Proposal)],['proposal'])
    def test_continuous_math(self):
        ell=np.array([.299,.587,.114]);d=3.;v=d*ell/(ell@ell)
        self.assertAlmostEqual(ell@v,d);self.assertAlmostEqual(v@v,d*d/(ell@ell))
        x=host_image(ROOT/'data/host/house.bmp').astype(float);m=JourneyProjection()
        np.testing.assert_allclose(m.coords(x+30),m.coords(x),atol=.003,rtol=0)
        self.assertTrue(np.all(m.ix.sum(0)>0))
    def test_native_receiver(self):
        a=np.zeros((320,432,3),np.uint8);reg=methods(FAST_METHODS,Profile())
        self.assertIs(receiver_image(reg['proposal'],a),a)
        self.assertEqual(receiver_image(reg['dc_dm'],a).shape,(512,512,3))
    def test_real_roundtrip(self):
        x=host_image(ROOT/'data/host/house.bmp');m=Proposal()
        for _,w in payloads(ROOT):
            y,k=m.embed(x,w);self.assertEqual(len(k),16);self.assertEqual(y.dtype,np.uint8)
            self.assertEqual(ber(w,m.extract(y,k)),0)
            self.assertTrue(np.isfinite(psnr(x,y)))
            self.assertEqual(m.last_audit['rgb_sse'],int(np.sum((y.astype(np.int32)-x)**2)))
            with Engine() as en: z,_=en.apply(y,operational24()[0])
            b=m.extract(z,k);self.assertEqual(b.shape,w.shape);self.assertTrue(np.isin(b,[0,255]).all())
if __name__=='__main__':unittest.main()
