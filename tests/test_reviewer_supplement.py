import unittest
import numpy as np
from watermark_pipeline.benchmark import reviewer_supplement as run
class SupplementTests(unittest.TestCase):
    def test_balanced(self):
        w=run.balanced(44);self.assertEqual(w.shape,(64,64));self.assertEqual((w>0).sum(),2048);np.testing.assert_array_equal(w,run.balanced(44))
        self.assertEqual(len({run.pack(x) for x in run.refs().values()}),5)
    def test_guarded(self):
        q=np.linspace(-10,10,10001);b=np.arange(len(q))%2
        for h in (0,.1,.25):
            k=b+2*np.rint((q-b)/2);np.testing.assert_allclose(run.guarded_reference(q,b,h),k+np.clip(q-k,-h,h),atol=1e-14)
    def test_signed_margin(self):
        q=np.array([0,.1,.4,.6,1.]);b=np.zeros(5,bool);m=run.margin_stats(q,b,.1,25.)
        self.assertAlmostEqual(m['safe_membership'],.4);self.assertAlmostEqual(m['correct_parity'],.6);self.assertAlmostEqual(m['min_margin'],-12.5);self.assertEqual(sum(m['hist_counts']),5)
    def test_threshold_small(self):
        self.assertTrue(np.isinf(run.conservative_threshold(np.arange(1100),.001)))
    def test_threshold_large(self):
        cal=np.linspace(0,1,20000);t=run.conservative_threshold(cal,.001);k=(cal>t).sum();self.assertLessEqual(run.cp_upper(k,len(cal)),.001);self.assertGreater(run.cp_upper(k+1,len(cal)),.001)
    def test_wrong_references(self):
        t=run.bits(run.balanced(42));a=list(run.wrong_candidates(t,7));self.assertEqual(sum(c=='independent_balanced' for c,_,_ in a),32)
        for c,_,w in a:
            self.assertFalse(np.array_equal(t,w));
            if c=='independent_balanced':self.assertEqual(w.sum(),2048)
    def test_budget_coverage(self):
        original=[{'id':f'o{i}','split':'negative_calibration' if i<1100 else 'negative_test'} for i in range(4900)]
        extra=[{'id':f'e{i}','split':'negative_calibration' if i<2900 else 'negative_test'} for i in range(3100)]
        plan=run.case_plan(original,extra)
        self.assertEqual(run.coverage_plan(plan),{'clean':[4000,4000],'N02':[1100,3800],'R02':[1100,3800]})
        self.assertEqual(sum(len(c) for _,c in plan),17800)
        self.assertEqual(32*7*len(run.POS_CASES)+128+17800,20840)
    def test_calibration_abstain(self):
        r=run.detection_row([.49,.51],[.48,.52],[.8,.9],.001)
        self.assertFalse(r['threshold_supported']);self.assertIsNone(r['observed_fpr']);self.assertIsNone(r['tpr'])
        r=run.detection_row(np.linspace(.4,.6,4000),np.full(4000,.5),[.8,.9],.001)
        self.assertTrue(r['threshold_supported']);self.assertEqual(r['fp'],0);self.assertTrue(r['target_supported_on_test'])
    def test_selective_cached_mock(self):
        import tempfile, hashlib
        from pathlib import Path
        from unittest.mock import patch
        from PIL import Image
        from watermark_pipeline.benchmark import reviewer_negatives as sn
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);annotation=root/'annotations_trainval2017.zip';annotation.write_bytes(b'fixture')
            names=[f'{i:012d}.jpg' for i in range(12)]
            def fake_fetch(url,path):
                i=int(Path(url).stem);Image.fromarray(np.full((32,32,3),i*17,np.uint8)).save(path)
            duplicate=hashlib.sha256(np.zeros((512,512,3),np.uint8).tobytes()).hexdigest()
            manifest={'hosts':[{'id':'original','dataset':'bundled','pixel_sha256':duplicate}]}
            with patch.object(sn,'image_names',return_value=names),patch.object(sn,'fetch',side_effect=fake_fetch) as f:
                rows=sn.selective(manifest,root,3,2,workers=2,annotations=annotation)
                self.assertEqual(len(rows),5);self.assertEqual(sum(h['split']=='negative_calibration' for h in rows),3)
                self.assertEqual(len({h['pixel_sha256'] for h in rows}),5);self.assertNotIn(duplicate,{h['pixel_sha256'] for h in rows})
                count=f.call_count;self.assertEqual(rows,sn.selective(manifest,root,3,2,workers=2,annotations=annotation));self.assertEqual(count,f.call_count)
    def test_standard_archive(self):
        import tempfile, json, zipfile
        from pathlib import Path
        from watermark_pipeline.benchmark.compact import package_results
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'results';sub=out/'reviewer_supplement';(sub/'cache').mkdir(parents=True)
            (sub/'cache/one.json').write_text('{}')
            (sub/'status.json').write_text('{"measurement_complete":true}')
            (sub/'positive_detection_predictions.csv').write_text('host,prediction\na,0101\n')
            (out/'summary.csv').write_text('method,nc\nproposal,.85\n')
            (out/'pipeline_status.json').write_text('{"status":"complete"}')
            archive,omitted=package_results(out)
            with zipfile.ZipFile(archive) as z:
                names=z.namelist();self.assertIsNone(z.testzip())
                self.assertIn('results/reviewer_supplement/status.json',names)
                self.assertIn('results/reviewer_supplement/positive_detection_predictions.csv',names)
                self.assertIn('results/pipeline_status.json',names)
                self.assertNotIn('results/reviewer_supplement/cache/one.json',names)
                self.assertIn('results/summary.csv',names)
            self.assertEqual(omitted,[])
    def test_default_config_wiring(self):
        cfg=run.read(run.ROOT/'configs/benchmark.json')
        self.assertTrue(cfg['reviewer_supplement']);self.assertEqual(cfg['supplement_negative_mode'],'budget')
        self.assertTrue(cfg['reviewer_experiments']);self.assertEqual(cfg['methods'],['all'])
if __name__=='__main__':unittest.main()
