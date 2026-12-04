"""Independent native-parameter and common-capacity checks, not paper replication."""
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from watermark_pipeline.baselines.methods import HessNha2023Hessenberg
from watermark_pipeline.shared.metrics import ber,psnr,ssim
from .data import host_image,payloads
from .attacks import apply_normal,normal60
from .runner import methods,access,make_baseline
from .fast_runtime import FAST_METHODS,deadline_reached
from .sources import SOURCES


def validate(root,manifest,out,ids=None,max_hosts=2):
    rows=[]; ids=ids or FAST_METHODS[1:]; out=Path(out); out.mkdir(parents=True,exist_ok=True)
    hosts=[h for h in manifest['hosts'] if h['split']=='development'][:max_hosts]
    for mid in ids:
        # Only Nha's adapter supports an explicitly different native payload.
        # Others use common-capacity source-equation checks; no native claim.
        for mode in (['common4096','native_parameter_check'] if mid=='hess_nha2023' else ['common4096']):
            for h in hosts:
                if deadline_reached(): raise TimeoutError('Baseline validation deadline')
                row={'source_doi':SOURCES[mid][0],'source_pdf':SOURCES[mid][1],'source_section':SOURCES[mid][2],'method':mid,'mode':mode,'host':h['id'],'status':'failed','paper_reproduction_verified':False,'access':access(mid),'disclosure':'Paper-guided equation and image sanity check; not exact published table reproduction'}
                try:
                    method=make_baseline(mid) if mode=='common4096' else HessNha2023Hessenberg(mode='original-rerun',wm_size=32)
                    host=host_image(h['path']); wm=payloads(root,'bundled_reference',42)[0][1]
                    if mode=='native_parameter_check':
                        wm=np.array(Image.fromarray(wm).resize((32,32),Image.Resampling.NEAREST)); row['disclosure']='Native 32x32 payload and threshold; retained tiling adapter is not verified native reproduction'
                    marked,key=method.embed(host,wm); pred=method.extract(marked,key)
                    if marked.shape!=host.shape or pred.shape!=wm.shape: raise ValueError('Incorrect output shape')
                    y=apply_normal(marked,next(c for c in normal60() if c.family=='jpeg' and c.params.get('quality')==70)); jb=ber(wm,method.extract(y,key)); cb=ber(wm,pred)
                    row.update(status='complete',payload_bits=wm.size,psnr=psnr(host,marked),ssim=ssim(host,marked),clean_ber=cb,jpeg70_ber=jb,clean_exact=bool(cb==0),review_required=bool(cb>.001 or jb>.45))
                except Exception as e: row.update(status='failed',error=f'{type(e).__name__}: {e}',review_required=True)
                rows.append(row); pd.DataFrame(rows).to_csv(out/'baseline_validation.csv',index=False)
