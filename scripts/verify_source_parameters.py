#!/usr/bin/env python3
from pathlib import Path
import argparse,sys,os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from watermark_pipeline.benchmark.data import host_image,sha,payload_manifest,PAYLOAD_PROTOCOL
from watermark_pipeline.benchmark.workflows import pixel_hash
from watermark_pipeline.benchmark.proposal import Profile
from watermark_pipeline.benchmark.reviewer_experiments import source_parameter_experiment
from watermark_pipeline.benchmark.pairing_audit import audit_pairs
import pandas as pd,json

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    host=ROOT/'data/host/airplane.bmp';manifest={'hosts':[dict(id='bundled_airplane',path=str(host),dataset='bundled',split='test',sha256=sha(host),pixel_sha256=pixel_hash(host_image(host)))],'mode':'pilot','seed':42,'payload_protocol':PAYLOAD_PROTOCOL,'watermarks':payload_manifest(ROOT)}
    prof=Profile.load(ROOT/'validation/consensus_pilot_profile.json');source_parameter_experiment(ROOT,manifest,prof,a.output,42,1,1,{'clean','N02','R02'})
    f=pd.read_csv(a.output/'source_parameters/all_cases.csv');assert len(f)==48 and (f.status=='complete').all();audit=audit_pairs(f,expected_pairs=2,tracks=('clean',),watermark_manifest=manifest['watermarks']);assert audit['fingerprints_verified'];(a.output/'pairing_audit.json').write_text(json.dumps(audit,indent=2));print('48 actual matched cases; exact watermark hashes verified')
if __name__=='__main__':main()
