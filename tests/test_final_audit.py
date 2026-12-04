import unittest,tempfile,json
from pathlib import Path
from watermark_pipeline.benchmark.audit import audit_results
class FinalAuditTests(unittest.TestCase):
    def test_missing_results_not_certified(self):
        with tempfile.TemporaryDirectory() as td:
            r=audit_results(td)
            self.assertFalse(r['all_checks_passed'])
            self.assertEqual(r['checks_passed'],0)
            self.assertTrue((Path(td)/'release_audit.csv').exists())
    def test_completed_failures_are_terminal_not_success(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td); (p/'pipeline_status.json').write_text(json.dumps({'stages':{'normal':{'status':'incomplete','coverage':{'planned':10,'complete':8,'failed':2,'pending':0}}}}))
            r=audit_results(td); c={x['check']:x for x in r['checks']}
            self.assertTrue(c['stage:normal']['passed']); self.assertFalse(c['main:proposal:normal']['passed'])
