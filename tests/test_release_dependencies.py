"""Regression tests for SafeSet release and stage prerequisites."""
import tempfile
import unittest
from pathlib import Path
from watermark_pipeline.benchmark.fast_runtime import FAST_METHODS
from watermark_pipeline.benchmark.runner import access, run_detection
from watermark_pipeline.benchmark.extended import security, math_validation
from watermark_pipeline.benchmark.proposal import uniform_profile

class ReleaseDependencyTests(unittest.TestCase):
    def test_all_fast_access_labels(self):
        labels = {mid: access(mid) for mid in FAST_METHODS}
        self.assertEqual(labels['proposal'], 'blind_public_parameters')
        self.assertEqual(labels['hess_nha2023'], 'blind_algorithm_key')
        self.assertEqual(len(labels), 8)

    def test_empty_main_store_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            p = uniform_profile()
            with self.assertRaisesRegex(RuntimeError, 'Detection requires completed positive'):
                run_detection(out, {}, p, out, ['proposal'])
            with self.assertRaisesRegex(RuntimeError, 'Security requires completed main'):
                security(out, {}, p, out, 42)
            with self.assertRaisesRegex(RuntimeError, 'Mathematical validation requires completed main'):
                math_validation(out, {}, p, out, 42)

if __name__ == '__main__':
    unittest.main()
