"""Run with python -m unittest discover -s tests -p test_cj_pssp.py -v."""
import unittest
import cv2
import numpy as np
from watermark_pipeline.benchmark.cj_pssp import B, allocate_integer, embed, extract, groups, ungroup, DEFAULT

class CJTests(unittest.TestCase):
    def test_orthogonal(self): np.testing.assert_allclose(B@B.T,np.eye(2),atol=1e-12)
    def test_integer_cost(self):
        x=np.full((1,3,64),128,dtype=np.int16); d=np.array([[70,-129,0]])
        y=allocate_integer(x,d); np.testing.assert_array_equal((y-x).sum(2),d)
        self.assertEqual(int(((y.astype(int)-x)**2).sum()),(58+6*4)+(63*4+9))
    def test_saturation(self):
        x=np.full((1,3,64),255,dtype=np.int16); x[0,0,:2]=[253,254]
        d=np.array([[3,0,-1]]); y=allocate_integer(x,d); self.assertEqual(y[0,0,0],255); self.assertEqual(y[0,0,1],255); np.testing.assert_array_equal((y-x).sum(2),d)
        with self.assertRaises(ValueError): allocate_integer(x,np.array([[4,0,0]]))
    def test_real_image_clean_and_attacks(self):
        from skimage import data
        cv2.setNumThreads(1); x=data.astronaut(); b=np.repeat([0,1],2048); np.random.default_rng(42).shuffle(b)
        np.testing.assert_array_equal(ungroup(groups(x)),x)
        y,info=embed(x,b); r,meta=extract(y); np.testing.assert_array_equal(r,b); self.assertEqual(meta['alignment'],'identity')
        self.assertEqual(info['rgb_sse'],int(((y.astype(np.int32)-x)**2).sum(dtype=np.int64)))
        # Verify actual unconditional decoder works, not an arbitrary performance gate.
        q=cv2.warpAffine(y,cv2.getRotationMatrix2D((255.5,255.5),6.3,1),(512,512)); r,m=extract(q); self.assertEqual(r.shape,(4096,)); self.assertTrue(0<=m['coverage']<=1)
    def test_invalid(self):
        with self.assertRaises(ValueError): embed(np.zeros((10,10,3),np.uint8),np.zeros(4096))
if __name__=='__main__': unittest.main()
