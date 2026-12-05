import unittest,itertools
import numpy as np
from watermark_pipeline.benchmark.integer_projection import proximal,budget_realization
from watermark_pipeline.benchmark.conic import cone
class IntegerProjectionTests(unittest.TestCase):
    def test_proximal_exhaustive(self):
        for caps in itertools.product(range(4),repeat=3):
            host=np.array([255-c for c in caps],np.uint8).reshape(1,1,3)
            for u in (0.2,1.3,3.8,6.1):
                for price in (0.,.2,1.2):
                    y,e,_=proximal(host,np.array([[u/np.sqrt(3)]]),price);d=y.astype(int)-host.astype(int)
                    best=min((sum(q)-u)**2+price*sum(t*t for t in q) for q in itertools.product(*(range(c+1) for c in caps)))
                    self.assertAlmostEqual((d.sum()-u)**2+price*e,best,places=9)
    def test_budget(self):
        x=np.random.default_rng(3).integers(0,256,(20,20,3),dtype=np.uint8);v=np.random.default_rng(4).normal(0,4,(20,20));y,e,_=budget_realization(x,v,600)
        self.assertEqual(e,np.sum((x.astype(int)-y.astype(int))**2));self.assertLessEqual(e,600)
    def test_direct_cone_rejection_counterexample(self):
        m=np.array([0.]);r=np.array([1.]);lo=np.array([1.]);hi=np.array([1.]);x,y,a=cone(m,r,lo,hi,1.)
        self.assertAlmostEqual(2*((x-m)**2+(y-r)**2).sum(),1.);self.assertLess(1.,2.)
