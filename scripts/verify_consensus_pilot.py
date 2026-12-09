#!/usr/bin/env python3
"""Replay the archived Airplane logo pilot, not a full benchmark."""
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
import numpy as np,pandas as pd
from watermark_pipeline.benchmark.proposal import Profile,Proposal,rgb_sse
from watermark_pipeline.benchmark.data import host_image,payloads
from watermark_pipeline.benchmark.runner import stable
from watermark_pipeline.benchmark.attacks import normal60,apply_normal
from watermark_pipeline.benchmark.workflows import Engine,operational24
from watermark_pipeline.shared.metrics import nc,ber,psnr,ssim

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,default=Path('consensus_pilot_cases.csv')); args=ap.parse_args()
    model=Proposal(Profile.load(ROOT/'validation/consensus_pilot_profile.json'))
    host=host_image(ROOT/'data/host/airplane.bmp'); hid='bundled_airplane'; wid,wm=next((k,w) for k,w in payloads(ROOT,hid,42) if k=='logo2')
    y,_=model.embed(host,wm)
    assert model.last_audit['integer_certified'] and np.array_equal(model.extract(y),wm)
    rows=[]
    def record(track,c,im):
        pred=model.extract(im);rows.append(dict(track=track,id=c.id,ber=ber(wm,pred),nc=nc(wm,pred)))
    for c in normal60(): record('normal',c,apply_normal(y,c,int(stable([hid,wid,c.id,42])[:8],16)))
    with Engine() as e:
        for c in operational24(): record('operational',c,e.apply(y,c)[0])
    frame=pd.DataFrame(rows);args.output.parent.mkdir(parents=True,exist_ok=True);frame.to_csv(args.output,index=False)
    print('PSNR',psnr(host,y),'SSIM',ssim(host,y),'RGB SSE',rgb_sse(host,y)); print(frame.groupby('track')[['ber','nc']].mean()); print(model.last_audit)
if __name__=='__main__': main()
