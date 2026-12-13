"""Deterministic COCO train2017 subset, with no full train-image ZIP download."""
import hashlib,json,os,time,zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
from watermark_pipeline.benchmark.data import host_image,sha

ANNOTATIONS='https://images.cocodataset.org/annotations/annotations_trainval2017.zip'
IMAGE_ROOT='https://images.cocodataset.org/train2017/'

def fetch(url,path,attempts=3):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    partial=path.with_suffix(path.suffix+'.part')
    for attempt in range(attempts):
        try:
            with urlopen(Request(url,headers={'User-Agent':'JA-SPSSP-research/2.0'}),timeout=60) as response, partial.open('wb') as f:
                while chunk:=response.read(1024*1024):f.write(chunk)
            partial.replace(path);return
        except Exception:
            partial.unlink(missing_ok=True)
            if attempt==attempts-1:raise
            time.sleep(2**attempt)

def image_names(annotations):
    with zipfile.ZipFile(annotations) as z:
        # Captions metadata is smaller than the instance-annotation JSON.
        with z.open('annotations/captions_train2017.json') as f: data=json.load(f)
    names=sorted({r['file_name'] for r in data['images']})
    if len(names)!=118287 or any(len(n)!=16 or not n[:12].isdigit() or not n.endswith('.jpg') for n in names):
        raise ValueError('Unexpected COCO train2017 image manifest')
    return names

def selective(manifest,data,need_cal,need_test,seed=42,workers=12,annotations=None,archive=None):
    """Select by seeded order, skip exact pixel duplicates only; fetch failures abort.
    A separate cached manifest records source bytes and normalized pixel fingerprints.
    No host selection based on detector scores or attack outcomes.
    """
    n=need_cal+need_test
    if n==0:return []
    data=Path(data);dest=data/'supplement_train_selective';dest.mkdir(parents=True,exist_ok=True)
    annotations=Path(annotations or data/'annotations_trainval2017.zip')
    if archive:
        archive=Path(archive)
        with zipfile.ZipFile(archive) as z: names=sorted({Path(p).name for p in z.namelist() if Path(p).parent.name=='train2017' and p.endswith('.jpg')})
        if len(names)!=118287:raise ValueError('Unexpected train2017 archive image count')
        source={'archive_sha256':sha(archive)}
    else:
        if not annotations.exists():fetch(ANNOTATIONS,annotations)
        names=image_names(annotations);source={'annotations_sha256':sha(annotations),'annotations_url':ANNOTATIONS}
    signature=hashlib.sha256(json.dumps([source,seed,need_cal,need_test,[(h['id'],h['pixel_sha256']) for h in manifest['hosts']]],sort_keys=True).encode()).hexdigest()
    mp=dest/f'manifest_{signature[:16]}.json'
    if mp.exists():
        saved=json.loads(mp.read_text())
        if saved['signature']==signature and len(saved['hosts'])==n:
            for h in saved['hosts']:h['path']=str((dest/Path(h['path']).name).resolve())
            if all(Path(h['path']).is_file() for h in saved['hosts']):return saved['hosts']
    existing={h['pixel_sha256'] for h in manifest['hosts']}
    ids={h['id'].split('_',1)[1] for h in manifest['hosts'] if h['dataset']=='coco'}
    names=[name for name in names if Path(name).stem not in ids]
    order=np.random.default_rng(seed).permutation(names).tolist();rows=[]
    def obtain(name):
        p=dest/name
        if not p.exists():
            if archive:
                with zipfile.ZipFile(archive) as z: raw=z.read('train2017/'+name)
                partial=p.with_suffix('.part');partial.write_bytes(raw);partial.replace(p)
            else:fetch(IMAGE_ROOT+name,p)
        # Validate file contents even if cached; no substitution for a failed image.
        try: pixel=hashlib.sha256(host_image(p).tobytes()).hexdigest()
        except Exception:
            p.unlink(missing_ok=True);raise
        return name,p,pixel,sha(p)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0,len(order),max(32,workers*4)):
            batch=order[start:start+max(32,workers*4)]
            for name,p,ph,rawhash in pool.map(obtain,batch):
                if ph in existing:continue
                existing.add(ph)
                rows.append({'id':'coco_train_'+Path(name).stem,'dataset':'coco_train2017','split':'negative_calibration' if len(rows)<need_cal else 'negative_test','path':str(p.resolve()),'sha256':rawhash,'pixel_sha256':ph,'source_url':IMAGE_ROOT+name})
                if len(rows)%250==0:print(f'Selective train negatives: {len(rows)}/{n}',flush=True)
                if len(rows)==n:break
            if len(rows)==n:break
    if len(rows)!=n:raise RuntimeError('Insufficient unique training negatives')
    temp=mp.with_suffix('.tmp');temp.write_text(json.dumps({'signature':signature,'source':source,'hosts':rows},sort_keys=True));temp.replace(mp)
    return rows

def case_plan(original,extra,conditions=('clean','N02','R02')):
    return [(h,tuple(conditions)) for h in original]+[(h,('clean',)) for h in extra]

def coverage_plan(plan,conditions=('clean','N02','R02')):
    return {c:[sum(c in cases and h['split']==s for h,cases in plan) for s in ('negative_calibration','negative_test')] for c in conditions}
