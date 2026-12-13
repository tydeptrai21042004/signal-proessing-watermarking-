import unittest, tempfile
from pathlib import Path
import numpy as np
import cv2
from watermark_pipeline.benchmark.active_proposal import Profile, Proposal, benchmark_nonce, research_key, phase, calibrate
from watermark_pipeline.benchmark.baseline_calibration import TARGETS,TOLERANCE
from watermark_pipeline.benchmark.runner import profile_identity,access
from watermark_pipeline.benchmark.data import host_image,payloads
from watermark_pipeline.shared.metrics import psnr,ber
ROOT=Path(__file__).resolve().parents[1]
class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cv2.setNumThreads(1);cls.x=host_image(ROOT/'data/host/house.bmp');cls.w=payloads(ROOT)[0][1]
    def test_nonce_isolation_and_explicit_receiver_contract(self):
        m=Proposal();y,k=m.embed(self.x,self.w);self.assertEqual(len(k),16)
        self.assertEqual(ber(self.w,m.extract(y,k)),0)
        with self.assertRaises(ValueError):m.extract(y)
        k2=bytes([k[0]^1])+k[1:];self.assertGreater(ber(self.w,m.identity_extract(y,k2)),.43)
        self.assertLess(ber(self.w,m.identity_extract(y,k2)),.57)
        self.assertEqual(ber(self.w,m.extract(y,k)),0)
        self.assertEqual(access('proposal'),'blind_keyed_asset_nonce')
    def test_different_profiles_and_targets(self):
        self.assertEqual(TARGETS,(35,40,45,50));self.assertEqual(TOLERANCE,.5)
        p=Profile();self.assertNotEqual(profile_identity(p),profile_identity(p.modified(period=[42.]*4)))
        m=Proposal(p);y,k=m.embed(self.x,self.w);n=Proposal(p.modified(period=[42.]*4));z,k2=n.embed(self.x,self.w)
        self.assertEqual(k,k2);self.assertFalse(np.array_equal(y,z));self.assertGreater(psnr(self.x,y),psnr(self.x,z))
    def test_fixed_point_map_equivalence(self):
        from watermark_pipeline.benchmark.canonical_receiver import screen_map,geometry,matrix
        M=matrix(np.array([[1.,.02],[0.,1.]]));n=16;H=W=512;_,_,_,_,xx,yy=geometry(n)
        mx=M[0,0]*xx+M[0,1]*yy+M[0,2];my=M[1,0]*xx+M[1,1]*yy+M[1,2]
        a,b=screen_map(n,H,W,tuple(M.ravel()));im=self.x[:,:,0]
        np.testing.assert_array_equal(cv2.remap(im,mx.reshape(-1,n),my.reshape(-1,n),cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE),cv2.remap(im,a,b,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE))
    def test_actual_development_calibration(self):
        p=calibrate([self.x],None,watermarks=[self.w]);pts=p.metadata['proposal_operating_points']
        self.assertEqual(set(pts),{'35','40','45','50'});self.assertEqual(len({tuple(x['period']) for x in pts.values()}),4)
        self.assertTrue(all(abs(x['dev_psnr']-float(k))<=.5 for k,x in pts.items()))
if __name__=='__main__':unittest.main()
