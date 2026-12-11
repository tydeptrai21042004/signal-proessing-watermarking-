"""Independent adapter checks at default and frozen calibrated parameters.
Native-capacity checks are separate; no paper-reproduction claim is inferred.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from PIL import Image
from watermark_pipeline.baselines.methods import HessNha2023Hessenberg
from watermark_pipeline.shared.metrics import ber,psnr,ssim,nc,ncc,to_bits
from .data import host_image,payloads
from .attacks import apply_normal,normal60,normalize
from .runner import access,make_baseline
from .fast_runtime import FAST_METHODS
from .sources import SOURCES
from .workflows import pixel_hash


def validate(root,manifest,out,ids=None,max_hosts=2):
    rows=[]; ids=ids or FAST_METHODS[1:]; out=Path(out); out.mkdir(parents=True,exist_ok=True)
    hosts=[h for h in manifest['hosts'] if h['split']=='development'][:max_hosts]
    pf=out/'public_profile.json'; calibrated=json.loads(pf.read_text()).get('metadata',{}).get('baseline_parameters',{}) if pf.exists() else {}
    jpeg=next(c for c in normal60() if c.family=='jpeg' and c.params.get('quality')==70)
    for mid in ids:
        modes=['common4096_default']+(['common4096_calibrated'] if mid in calibrated else [])+(['source_full_spectrum_check'] if mid=='hamidi_dft_dct2018' else [])+(['source_native32_check'] if mid=='hess_nha2023' else [])
        for mode in modes:
            for h in hosts:
                for label,wm in payloads(root,h['id'],manifest.get('seed',42)):

                    row={'source_doi':SOURCES[mid][0],'source_pdf':SOURCES[mid][1],'source_section':SOURCES[mid][2],'method':mid,'mode':mode,'host':h['id'],'payload':label,'status':'failed','paper_reproduction_verified':False,'access':access(mid),'disclosure':'Paper-guided adapter check; not exact published table reproduction'}
                    try:
                        host=host_image(h['path']); row['host_pixel_sha256']=pixel_hash(host)
                        if mode=='source_full_spectrum_check':
                            from .literature_baselines import HamidiFullSpectrumCheck
                            method=HamidiFullSpectrumCheck(); row['disclosure']='One bit per full-spectrum DCT block; real-IDFT projection disclosed; not ranked or certified author reproduction'
                        elif mode=='source_native32_check':
                            wm=np.asarray(Image.fromarray(wm).resize((32,32),Image.Resampling.NEAREST),dtype=np.uint8)
                            method=HessNha2023Hessenberg(mode='paper',wm_size=32,layout='sequential')
                            method.benchmark_parameters={'quantization_step':65.,'alpha':3.2,'wm_size':32,'layout':'sequential'}
                            row['disclosure']='Native capacity and parameters, resized study logo; not reproduction of published numerical tables'
                        else: method=make_baseline(mid,calibrated.get(mid) if mode=='common4096_calibrated' else None)
                        row.update(payload_bits=wm.size,watermark_sha256=hashlib.sha256(np.packbits(to_bits(wm)).tobytes()).hexdigest(),parameters=json.dumps(getattr(method,'benchmark_parameters',{'delta':18.75,'rounds':24,'structure':'full_spectrum_real_projection'}),sort_keys=True))
                        marked,key=method.embed(host.copy(),wm.copy()); pred=method.extract(marked,key)
                        if marked.shape!=host.shape or pred.shape!=wm.shape: raise ValueError('Incorrect output shape')
                        y=apply_normal(marked,jpeg); attacked=method.extract(normalize(y),key); jb=ber(wm,attacked); cb=ber(wm,pred)
                        row.update(imaginary_energy=getattr(method,'imaginary_energy',None),status='complete',psnr=psnr(host,marked),ssim=ssim(host,marked),clean_ber=cb,clean_nc=nc(wm,pred),jpeg70_ber=jb,jpeg70_nc=nc(wm,attacked),jpeg70_ncc=ncc(wm,attacked),clean_exact=bool(cb==0),review_required=bool(cb>.001 or jb>.45))
                    except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}',review_required=True)
                    rows.append(row); pd.DataFrame(rows).to_csv(out/'baseline_validation.csv',index=False)
