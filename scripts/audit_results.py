#!/usr/bin/env python3
"""Audit expanded result coverage without modifying measurements."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from watermark_pipeline.benchmark.audit import audit_results
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('output',type=Path); a=p.parse_args()
    r=audit_results(a.output); print(f"Audit checks passed: {r['checks_passed']}/{r['checks_total']}")
    sys.exit(0 if r['all_checks_passed'] else 2)
