import unittest
import pandas as pd
from watermark_pipeline.benchmark.pairing_audit import audit_pairs
class PairAuditTests(unittest.TestCase):
 def fixture(self):
  return pd.DataFrame([dict(method=m,host='host',payload='logo',track='clean',case='clean',seed=42,status='complete',host_pixel_sha256='a'*64,watermark_sha256='b'*64,attack_seed=2,payload_bits=4096) for m in ('proposal','baseline')])
 def check(self,d):return audit_pairs(d,['proposal','baseline'],expected_pairs=1,tracks=('clean',))
 def test_exact(self):self.assertTrue(self.check(self.fixture())['fingerprints_verified'])
 def test_missing(self):self.assertFalse(self.check(self.fixture().iloc[:1])['identity_matched'])
 def test_changed_watermark(self):
  d=self.fixture();d.loc[1,'watermark_sha256']='c'*64;self.assertFalse(self.check(d)['fingerprints_verified'])
 def test_failed(self):
  d=self.fixture();d.loc[1,'status']='failed';self.assertFalse(self.check(d)['complete'])
 def test_legacy(self):self.assertFalse(self.check(self.fixture().drop(columns='watermark_sha256'))['fingerprints_verified'])
 def test_duplicate(self):
  d=self.fixture();self.assertFalse(self.check(pd.concat([d,d]))['identity_matched'])

 def test_same_pattern_across_hosts(self):
  a=self.fixture(); b=a.copy(); b["host"]="host2"; b["watermark_sha256"]="c"*64
  self.assertFalse(audit_pairs(pd.concat([a,b]),["proposal","baseline"],expected_pairs=2,tracks=("clean",))["fingerprints_verified"])
