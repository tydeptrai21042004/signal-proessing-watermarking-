import os, unittest
from unittest.mock import patch
import numpy as np
from watermark_pipeline.benchmark.proposal import Proposal, Profile, InfeasibleEmbedding, balanced, rgb_sse, uniform_profile, gate_policy
from watermark_pipeline.benchmark.optimization import energy_budget
class RelaxedGateTests(unittest.TestCase):
    def setUp(self):
        self.host=np.random.default_rng(7).integers(10,245,(512,512,3),dtype=np.uint8)
        self.bits=balanced(11)
        p=uniform_profile(22.)
        self.profile=Profile(p.indices,p.delta,p.down,p.up,dict(objective='geometric_mean',target_psnr=100.,budget_fraction=.7,projection_geometry='fixed',integer_correction=False,direct_repair=False,joint_feasibility=False))
    def test_legacy_strict_cannot_reenable_gates(self):
        with patch.dict(os.environ,{'PSSP_GATE_POLICY':'strict'}):
            m=Proposal(self.profile); y,_=m.embed(self.host,self.bits)
            self.assertEqual(gate_policy(),'relaxed')
            self.assertEqual(y.shape,self.host.shape)
            self.assertTrue(m.last_audit['image_generated'])
            self.assertFalse(m.last_audit['integer_certified'])
    def test_relaxed_measures_real_candidate(self):
        with patch.dict(os.environ,{'PSSP_GATE_POLICY':'relaxed'}):
            m=Proposal(self.profile); y,target,clip,energy=m._embed(self.host,self.bits)
            self.assertEqual(y.shape,self.host.shape); self.assertEqual(y.dtype,np.uint8)
            self.assertTrue(m.last_audit['relaxed_fallback']); self.assertFalse(m.last_audit['integer_certified'])
            self.assertEqual(m.last_audit['realized_clean_errors'],np.count_nonzero(m.extract(y)!=self.bits))
            self.assertEqual(m.last_audit['rgb_budget_met'],rgb_sse(self.host,y)<=energy_budget(100.))
            self.assertTrue(m.last_audit['image_generated'])
            self.assertEqual(m.last_audit['actual_clean_ber'],np.count_nonzero(m.extract(y)!=self.bits)/4096)
            self.assertEqual(m.last_audit['clean_exact'],np.array_equal(m.extract(y),self.bits))
            self.assertEqual(m.last_audit['requested_psnr_met'],rgb_sse(self.host,y)<=energy_budget(100.))
            self.assertFalse(m.last_audit['direct_repair']); self.assertFalse(m.last_audit['joint_feasibility'])
            self.assertTrue(np.array_equal(m.decode_coordinates(target),self.bits))
    def test_real_errors_not_swallowed(self):
        with patch.dict(os.environ,{'PSSP_GATE_POLICY':'relaxed'}):
            with self.assertRaises(ValueError): Proposal(self.profile).embed(self.host,np.zeros(5))
if __name__=='__main__': unittest.main()
