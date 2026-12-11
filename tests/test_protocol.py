import unittest, tempfile, json
from pathlib import Path
import numpy as np
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS, DETECTION_IDS, SENSITIVITY_IDS, stratified_hosts
from watermark_pipeline.benchmark.runner import Store, run, conditions, run_detection
from watermark_pipeline.benchmark.data import prepare, host_image
from watermark_pipeline.benchmark.proposal import Proposal, uniform_profile, balanced
from watermark_pipeline.baselines.common.chaos import arnold_scramble, arnold_unscramble
from watermark_pipeline.baselines.methods.hess_nha2023 import _arnold_transform
from watermark_pipeline.benchmark.runner import methods
from watermark_pipeline.benchmark.active_proposal import Profile as ActiveProfile
ROOT=Path(__file__).resolve().parents[1]

class ProtocolTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(FAST_METHODS),8)
        self.assertEqual(len(conditions('all')),85)
        self.assertEqual(len([c for _,c in conditions('all') if c.id in DETECTION_IDS]),15)
        self.assertEqual(len([c for _,c in conditions('all') if c.id in SENSITIVITY_IDS]),13)
        h=[{'dataset':d,'id':str(i)} for i,d in enumerate(['a','a','b','b','c','c'])]
        self.assertEqual({x['dataset'] for x in stratified_hosts(h,3)},{'a','b','c'})
    def test_arnold_equivalence(self):
        src=np.arange(64*64,dtype=np.int32).reshape(64,64); ref=src.copy()
        for _ in range(17):
            dst=np.zeros_like(ref)
            for x in range(64):
                for y in range(64): dst[(x+y)%64,(x+2*y)%64]=ref[x,y]
            ref=dst
        np.testing.assert_array_equal(_arnold_transform(src,17),ref)
        np.testing.assert_array_equal(arnold_scramble(src,17),ref.astype(np.uint8))
        np.testing.assert_array_equal(arnold_unscramble(ref,17),src.astype(np.uint8))
    def test_hessenberg_receiver_equivalence(self):
        from scipy.linalg import hessenberg
        from watermark_pipeline.baselines.methods.hess_nha2023 import _extract_bit_h22
        rng=np.random.default_rng(42)
        for block in rng.integers(0,256,(256,4,4)).astype(float):
            old,_=hessenberg(block,calc_q=True); new=hessenberg(block,calc_q=False,check_finite=False)
            self.assertEqual(_extract_bit_h22(old[1,1],15),_extract_bit_h22(new[1,1],15))
    def test_proposal_shared_coordinates(self):
        p=Proposal(uniform_profile()); host=host_image(ROOT/'data/host/pepper.bmp'); wm=balanced(42)
        marked,t,s,_=p.embed_details(host,wm); pred,diag=p.extract_diagnostic(marked,t,s)
        np.testing.assert_array_equal(pred,p.extract(marked)); self.assertEqual(diag,p.diagnostic(marked,t,s,wm))
    def test_parallel_resume_and_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); manifest=prepare(ROOT,p/'data'); profile=ActiveProfile(); ids=['dc_dm','proposal']
            a=run(ROOT,manifest,profile,p/'serial',ids,'normal',max_hosts=1,case_limit=2)
            b=run(ROOT,manifest,profile,p/'parallel',ids,'normal',max_hosts=1,case_limit=2,workers=2)
            fa=a.frame().sort_values('id'); fb=b.frame().sort_values('id')
            self.assertEqual(len(fb),8); self.assertTrue((fb.status=='complete').all())
            for col in ('id','prediction','truth','ber','nc','psnr','ssim','mse'):
                np.testing.assert_array_equal(fa[col].to_numpy(),fb[col].to_numpy())
            b.db.close(); a.db.close()
            b=run(ROOT,manifest,profile,p/'parallel',ids,'normal',max_hosts=1,case_limit=2,workers=2)
            self.assertEqual(len(b.frame()),8); self.assertEqual(json.loads((p/'parallel/progress_normal.json').read_text())['pending'],0)
            run_detection(ROOT,manifest,profile,p/'parallel',ids,condition_ids={'clean'},workers=2)
            self.assertEqual(json.loads((p/'parallel/progress_detection.json').read_text())['complete'],4); b.db.close()

if __name__=='__main__': unittest.main()
