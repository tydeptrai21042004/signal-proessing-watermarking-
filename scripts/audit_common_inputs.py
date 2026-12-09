#!/usr/bin/env python3
"""Usage: python scripts/audit_common_inputs.py results/all_cases.csv --expected-pairs 64"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from watermark_pipeline.benchmark.pairing_audit import audit_pairs
from watermark_pipeline.benchmark.data import payload_manifest
p=argparse.ArgumentParser();p.add_argument('csv');p.add_argument('--expected-pairs',type=int);p.add_argument('--output');p.add_argument('--allow-legacy',action='store_true');a=p.parse_args()
r=audit_pairs(pd.read_csv(a.csv,low_memory=False),expected_pairs=a.expected_pairs,watermark_manifest=None if a.allow_legacy else payload_manifest(Path(__file__).resolve().parents[1]))
text=json.dumps(r,indent=2);print(text)
if a.output:Path(a.output).write_text(text+'\n')
raise SystemExit(0 if r['complete'] and (r['fingerprints_verified'] or a.allow_legacy) else 1)
