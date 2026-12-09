import unittest
from pathlib import Path
import numpy as np,pandas as pd
from watermark_pipeline.benchmark.data import payloads,payload_manifest
from watermark_pipeline.benchmark.pairing_audit import audit_pairs
from watermark_pipeline.benchmark.runner import make_baseline
from watermark_pipeline.benchmark.consensus import views
from watermark_pipeline.benchmark.literature_baselines import HamidiFullSpectrumCheck
from watermark_pipeline.baselines.methods.hess_nha2023 import _arnold_index
ROOT=Path(__file__).resolve().parents[1]
class FinalProtocolTests(unittest.TestCase):
    def test_exact_manifest(self):
        m=payload_manifest(ROOT);self.assertEqual([x['file'] for x in m],['Cc.logo.circle.png','wm.png'])
        rows=[dict(method='proposal',host='h',payload=x['id'],track='clean',case='clean',seed=42,status='complete',host_pixel_sha256='a'*64,watermark_sha256=x['watermark_sha256'],attack_seed=42,payload_bits=4096) for x in m]
        frame=pd.DataFrame(rows);self.assertTrue(audit_pairs(frame,['proposal'],2,('clean',),m)['fingerprints_verified'])
        frame.loc[0,'watermark_sha256']='f'*64;self.assertFalse(audit_pairs(frame,['proposal'],2,('clean',),m)['fingerprints_verified'])
    def test_nha_sequential_layout(self):
        m=make_baseline('hess_nha2023');self.assertEqual(m.quantization_step,65);self.assertEqual(m.layout,'sequential')
        w=np.arange(4096).reshape(64,64);self.assertEqual(m._bit_for_block(1,0,w,128),128);self.assertEqual(m._bit_for_block(32,0,w,128),0)
    def test_hamidi_source_params(self):
        m=make_baseline('hamidi_dft_dct2018');self.assertEqual(m.delta,9600/512);np.testing.assert_array_equal(m.perm,_arnold_index(64,24))
        h=HamidiFullSpectrumCheck();self.assertEqual(h._analysis(np.zeros((512,512,3),np.uint8))[-1].shape,(4096,8,8))
    def test_ordered_view_bank(self):
        x=np.zeros((512,512,3),np.uint8);self.assertEqual(len(views(x,'individual')),6);self.assertEqual(len(views(x,'ordered')),8)
if __name__=='__main__':unittest.main()
