import unittest,tempfile,json
from pathlib import Path
import numpy as np
import pandas as pd
from watermark_pipeline.benchmark.data import payloads,host_image
from watermark_pipeline.benchmark.reviewer_experiments import paired_metrics,mechanism_experiment
from watermark_pipeline.benchmark.proposal import Profile,_CARRIERS
from watermark_pipeline.benchmark.local_fourier import MODE_UNIT_RATIOS
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
ROOT=Path(__file__).resolve().parents[1]
class ReviewerExpansionTests(unittest.TestCase):
    def test_original_two_patterns(self):
        a=payloads(ROOT,'a',42); b=payloads(ROOT,'b',99)
        self.assertEqual([k for k,_ in a],['logo1','logo2'])
        for (_,x),(_,y) in zip(a,b):
            np.testing.assert_array_equal(x,y);self.assertEqual(x.shape,(64,64));self.assertEqual(x.dtype,np.uint8)
        self.assertEqual(len(payloads(ROOT,'a',42)),2)
        with self.assertRaises(ValueError): payloads(ROOT,'a',42,all_patterns=True)
    def test_single_primary(self):
        self.assertEqual(len(FAST_METHODS),8); self.assertEqual(FAST_METHODS.count('proposal'),1)
        self.assertFalse(any(m.startswith('A') for m in FAST_METHODS))
        c=json.loads((ROOT/'configs/benchmark.json').read_text()); self.assertFalse(c.get('all_payloads',False)); self.assertFalse(c['include_diagnostics']);self.assertEqual(c['proposal_variant'],'consensus')
    def fixture(self):
        return pd.DataFrame([dict(method=m,host=h,payload='logo1',track='normal',case='N02',seed=42,status='failed' if m=='proposal' and h=='b' else 'complete',nc=.8 if m=='proposal' else .7,ber=.2 if m=='proposal' else .3,ncc=.6 if m=='proposal' else .4) for h in ['a','b'] for m in ['proposal','dc_dm']])
    def test_paired_failure_accounting(self):
        r=paired_metrics(self.fixture()); n=r[r.metric=='nc'].iloc[0];self.assertEqual(n.complete_matched_cases,1);self.assertEqual(n.both_attempted_cases,2);self.assertAlmostEqual(n.mean_host_difference,.1);self.assertAlmostEqual(n.failure_as_worst_case_difference,-.3)
    def test_duplicate_rejected(self):
        a=self.fixture();self.assertRaises(ValueError,paired_metrics,pd.concat([a,a]))
    def test_missing_not_imputed(self):
        r=paired_metrics(self.fixture().iloc[:3]);self.assertTrue((r.union_observed_cases==2).all());self.assertTrue((r.both_attempted_cases==1).all())
    def test_mode_gain_mechanism(self):
        p=Profile(_CARRIERS,14,3.5,3.5,dict(chart='bandwise',band_units=np.asarray(MODE_UNIT_RATIOS)*100,objective='geometric_mean',budget_fraction=.7,target_psnr=50.2,projection_geometry='conic',spectral_basis='mode_local16',channel_consensus=True))
        with tempfile.TemporaryDirectory() as d:
            h={'path':str(ROOT/'data/host/airplane.bmp'),'id':'airplane','dataset':'bundled','split':'test'};mechanism_experiment({'hosts':[h]},p,Path(d),1)
            r=json.loads((Path(d)/'mechanism_summary.json').read_text());self.assertEqual(r['complete'],6);self.assertEqual(r['failed'],0);self.assertLess(r['channels'][0]['max_relative_error'],1e-9)
if __name__=='__main__':unittest.main()
