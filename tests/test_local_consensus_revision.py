import unittest
import numpy as np
from watermark_pipeline.benchmark.proposal import Proposal, Profile, _CARRIERS, _REFS, _REF_GROUP
from watermark_pipeline.benchmark.local_fourier import order, NC, MODE_UNIT_RATIOS
from watermark_pipeline.benchmark.runner import profile_identity, stable

class LocalConsensusTests(unittest.TestCase):
    def profile(self,local=True,consensus=False):
        return Profile(_CARRIERS,14,3.5,3.5,dict(chart='bandwise',band_units=np.asarray(MODE_UNIT_RATIOS)*100,
            objective='geometric_mean',budget_fraction=.7,target_psnr=50.2,projection_geometry='conic',
            spectral_basis='mode_local16' if local else 'global_fft',channel_consensus=consensus))
    def test_orthogonal_round_trip(self):
        m=Proposal(self.profile()); x=np.random.default_rng(123).normal(size=(512,512)); z=m.forward(x)
        np.testing.assert_allclose(m.inverse(z),x,atol=1e-12)
        self.assertAlmostEqual(float(2*np.sum(abs(z)**2)),float(np.sum(x*x)),places=7)
    def test_mode_homogeneity_and_disjointness(self):
        p=self.profile(); bank=np.r_[p.indices,_REFS]; g=np.r_[p._band_groups,_REF_GROUP]; j=order()[bank[:,0]*256+bank[:,1]-1]
        self.assertEqual(len(np.unique(j)),len(j))
        for k in range(8): self.assertEqual(len(np.unique(j[g==k]%NC)),1)
    def test_profile_isolation(self):
        x=np.random.default_rng(44).normal(size=(512,512)); a=Proposal(self.profile(False)); b=Proposal(self.profile()); f=a.forward(x)
        b.forward(x); np.testing.assert_array_equal(a.forward(x),f)
    def test_identity(self):
        keys={stable(profile_identity(self.profile(False))),stable(profile_identity(self.profile())),stable(profile_identity(self.profile(consensus=True)))}
        self.assertEqual(len(keys),3)
    def test_invalid_basis(self):
        with self.assertRaises(ValueError): self.profile(False,True)

    def test_profile_clone_metadata_and_identity(self):
        a=self.profile(consensus=True); b=Profile(**a.as_dict()); b.metadata['channel_consensus']=False
        b.metadata['band_units'][0]=999
        self.assertTrue(a.metadata['channel_consensus']); self.assertNotEqual(a.metadata['band_units'][0],999)
        c=Profile(**a.as_dict()); c.metadata['consensus_channels']='ordered'
        self.assertNotEqual(stable(profile_identity(a)),stable(profile_identity(c)))
