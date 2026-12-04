"""Independent convex reference and source-registry checks."""
import unittest
import numpy as np
from scipy.optimize import minimize
from watermark_pipeline.benchmark.conic import band_projection
from watermark_pipeline.benchmark.sources import SOURCES
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.recent_baselines import a2_nearest

class ConicTests(unittest.TestCase):
    def test_one_publication_per_baseline(self):
        self.assertEqual(FAST_METHODS[1:],list(SOURCES))
        self.assertEqual(len(SOURCES),len({v[0] for v in SOURCES.values()}))
        self.assertEqual(len(SOURCES),len({v[1] for v in SOURCES.values()}))
    def test_cone_against_independent_qp(self):
        rng=np.random.default_rng(72)
        for _ in range(20):
            r=rng.uniform(1,10,5); m=rng.uniform(0,30,7); unit=4.; a=r.mean()/unit
            d=np.full(7,4.); t=np.round(m/a/d)*d+.4
            x,y,z,e0,e=band_projection(m,r,t,d,a,unit,'conic')
            _,_,_,_,er=band_projection(m,r,t,d,a,unit,'radial')
            self.assertLessEqual(e,er+1e-7); self.assertLessEqual(er,e0+1e-7)
            k=np.floor(t/d+.5); guard=d/2-abs(t-k*d); lo=np.maximum(0,k*d-d/2+guard); hi=k*d+d/2-guard
            def fun(v): return 2*(np.sum((v[:7]-m)**2)+np.sum((v[7:12]-r)**2))
            cons=[{'type':'eq','fun':lambda v:np.sum(v[7:12])-5*unit*v[-1]}, {'type':'ineq','fun':lambda v:np.r_[v[:7]-lo*v[-1],hi*v[-1]-v[:7]]}]
            res=minimize(fun,np.r_[a*t,r,a],constraints=cons,bounds=[(0,None)]*12+[(1e-10,None)],method='SLSQP',options={'ftol':1e-9,'maxiter':250})
            self.assertTrue(res.success or abs(res.fun-e)<1e-5,res.message); self.assertAlmostEqual(res.fun,e,places=4)
            np.testing.assert_allclose(y.mean()/unit, x[0]/z[0] if z[0] else y.mean()/unit,atol=1e-8)
            self.assertTrue(np.all(z>=lo-1e-8) and np.all(z<=hi+1e-8))
    def test_a2_exact_quantization(self):
        rng=np.random.default_rng(3); z=rng.uniform(-40,40,(100,2)); d=7.
        G=np.array([[1.,0.],[.5,np.sqrt(3)/2]])*d; kk=np.array([(i,j) for i in range(-20,21) for j in range(-20,21)])
        for parity in (None,np.tile([1,0],(len(z),1))):
            p,k=a2_nearest(z,d,parity); pool=kk if parity is None else kk[np.all(kk%2==[1,0],axis=1)]
            ref=np.min(np.sum((z[:,None,:]-(pool@G)[None,:,:])**2,axis=-1),axis=1)
            np.testing.assert_allclose(np.sum((z-p)**2,axis=1),ref,atol=1e-10)
