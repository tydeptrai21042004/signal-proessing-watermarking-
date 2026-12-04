import tempfile, unittest
from pathlib import Path
import numpy as np
from watermark_pipeline.benchmark.detection import evaluate
from watermark_pipeline.benchmark.proposal import Proposal, uniform_profile, Profile, parity, L
from watermark_pipeline.benchmark.reviewer import evidence_map

class ReviewerEvidenceTests(unittest.TestCase):
    def test_low_fpr_resolution(self):
        a=np.linspace(.4,.55,1100); b=np.full(3800,.4)
        r=evaluate(a,b,np.full(32,.8),.001)
        self.assertTrue(r['target_resolvable']); self.assertTrue(r['ci_upper_below_target'])
        self.assertEqual(r['false_positives'],0); self.assertEqual(r['true_positives'],32)
        self.assertLess(r['tpr_ci_low'],1.)
        self.assertFalse(evaluate(a[:500],b,np.full(32,.8),.001)['target_resolvable'])
    def test_prescribed_guards(self):
        d=14.; p=uniform_profile(d); z=np.linspace(0,200,L); b=np.arange(L)%2; a=np.ones(L)
        for guard in (d/4,d/2):
            md=dict(p.metadata,objective='prescribed_margin',target_psnr=50.2,budget_fraction=.7)
            method=Proposal(Profile(p.indices,d,guard,guard,md)); t=method.targets(z,b,a,1e9)
            np.testing.assert_array_equal(parity(t,d),b)
            self.assertTrue(np.all(d/2-abs(t-np.floor(t/d+.5)*d)>=guard-1e-10))
            with self.assertRaises(ValueError): method.targets(z,b,a,0.)
    def test_map_does_not_certify_missing_results(self):
        with tempfile.TemporaryDirectory() as td:
            evidence_map(Path(td)); import pandas as pd
            t=pd.read_csv(Path(td)/'reviewer_evidence.csv'); self.assertEqual(len(t),10)
            self.assertFalse((t.artifact_status=='present_check_coverage').any())
if __name__=='__main__': unittest.main()
