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

def _legacy_selective(manifest,data,need_cal,need_test,seed=42,workers=12,annotations=None,archive=None):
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

# Pinned dataset revision (2024-12-09 upload). Only training shards are used.
PARQUET_REPO = 'AbdoTW/COCO_2017'
PARQUET_REVISION = '16c28f4'
PARQUET_ROOT = f'https://huggingface.co/datasets/{PARQUET_REPO}/resolve/{PARQUET_REVISION}/data/'


def parquet_rows(path, seed):
    """Yield embedded image bytes in seeded row-group/row order, bounded memory."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    if not {'id', 'coco_url', 'image'}.issubset(pf.schema_arrow.names):
        raise ValueError('Unexpected COCO parquet schema')
    rng = np.random.default_rng(seed)
    for group in rng.permutation(pf.num_row_groups):
        table = pf.read_row_group(int(group), columns=['id', 'coco_url', 'image'])
        for index in rng.permutation(table.num_rows):
            i = int(index)
            yield {k: table[k][i].as_py() for k in ('id', 'coco_url', 'image')}


def _parquet_file(dest, index):
    """Validate cached shard against recorded digest; retry corrupt downloads."""
    import pyarrow.parquet as pq
    name = f'train-{index:05d}-of-00040.parquet'
    path = dest / name
    meta = path.with_suffix('.sha256')
    def validate():
        pf = pq.ParquetFile(path)
        if not {'id', 'coco_url', 'image'}.issubset(pf.schema_arrow.names) or pf.metadata.num_rows < 1:
            raise ValueError('Invalid COCO train shard')
    if path.exists() and meta.exists() and sha(path) == meta.read_text().strip():
        try:
            validate()
            return path
        except Exception:
            pass
    for attempt in range(2):
        path.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
        try:
            print(f'Downloading COCO training shard {index}: {PARQUET_ROOT+name}', flush=True)
            fetch(PARQUET_ROOT+name, path)
            validate()
            digest = sha(path)
            tmp = meta.with_suffix('.tmp'); tmp.write_text(digest); tmp.replace(meta)
            return path
        except Exception:
            path.unlink(missing_ok=True)
            if attempt == 1: raise
    raise RuntimeError('Unreachable shard download failure')


def parquet_selective(manifest, data, need_cal, need_test, seed=42):
    """Sample two fixed train shards; expand deterministically only for shortfalls.

    The subset is not a uniform sample of the entire COCO train split. Selection
    and split assignment are independent of watermark scores. No official COCO
    endpoint or external image URLs are accessed.
    """
    n = need_cal + need_test
    if n == 0: return []
    if min(need_cal, need_test) < 0: raise ValueError('Negative sample count')
    dest = Path(data) / 'supplement_train_parquet_v1'; dest.mkdir(parents=True, exist_ok=True)
    shards = dest / 'shards'; shards.mkdir(exist_ok=True)
    images = dest / 'images'; images.mkdir(exist_ok=True)
    source = {'repo': PARQUET_REPO, 'revision': PARQUET_REVISION, 'selection': 'first_two_shards_balanced_quota_seeded_row_groups_v1'}
    signature = hashlib.sha256(json.dumps([source, seed, need_cal, need_test, [(h['id'], h['pixel_sha256'], h['split']) for h in manifest['hosts']]], sort_keys=True).encode()).hexdigest()
    mp = dest / f'manifest_{signature[:16]}.json'
    if mp.exists():
        saved = json.loads(mp.read_text())
        if saved.get('signature') == signature and len(saved.get('hosts', [])) == n:
            rows = saved['hosts']
            for h in rows: h['path'] = str((images / Path(h['path']).name).resolve())
            if all(Path(h['path']).is_file() and sha(h['path']) == h['sha256'] for h in rows):
                print(f'Reusing {n} verified COCO shard negatives', flush=True)
                return rows
    existing = {h['pixel_sha256'] for h in manifest['hosts']}
    existing_ids = {h['id'].rsplit('_',1)[-1] for h in manifest['hosts'] if h['dataset'].startswith('coco')}
    rows = []; used = []
    for index in range(40):
        # Both initial shards contribute; later shards fill only a shortfall.
        goal = (n+1)//2 if index == 0 else n
        if len(rows) >= goal: continue
        path = _parquet_file(shards, index)
        shard_digest = sha(path)
        used.append({'file': path.name, 'sha256': shard_digest, 'url': PARQUET_ROOT+path.name})
        for row in parquet_rows(path, seed + index):
            ident = int(row['id']); name = f'{ident:012d}.jpg'
            if str(row['coco_url']).split('?')[0].rsplit('/',2)[-2:] != ['train2017', name]:
                raise ValueError(f'Unexpected train image identity: {row["coco_url"]}')
            if name[:-4] in existing_ids: continue
            raw = row['image'].get('bytes')
            if not isinstance(raw, bytes) or not raw:
                raise ValueError(f'Missing embedded image bytes: {name}')
            target = images / name
            digest = hashlib.sha256(raw).hexdigest()
            if not target.exists() or sha(target) != digest:
                partial = target.with_suffix('.part'); partial.write_bytes(raw); partial.replace(target)
            pixel = hashlib.sha256(host_image(target).tobytes()).hexdigest()
            if pixel in existing: continue
            existing.add(pixel); existing_ids.add(name[:-4])
            rows.append({'id':'coco_train_'+name[:-4], 'dataset':'coco_train2017', 'path':str(target.resolve()), 'sha256':digest, 'pixel_sha256':pixel, 'source_url':str(row['coco_url']), 'source_shard':path.name, 'source_shard_sha256':shard_digest, 'source_revision':PARQUET_REVISION})
            if len(rows)%250 == 0: print(f'COCO shard negatives: {len(rows)}/{n}', flush=True)
            if len(rows) >= goal: break
        if len(rows) == n: break
    if len(rows) != n: raise RuntimeError(f'Insufficient unique training negatives: {len(rows)}/{n}')
    # Independently permute the assembled cohort before assigning disjoint splits.
    rows = [rows[int(i)] for i in np.random.default_rng(seed ^ 0xA5A5A5A5).permutation(n)]
    for i, h in enumerate(rows): h['split'] = 'negative_calibration' if i < need_cal else 'negative_test'
    tmp = mp.with_suffix('.tmp'); tmp.write_text(json.dumps({'signature':signature,'source':source,'shards':used,'hosts':rows},sort_keys=True)); tmp.replace(mp)
    return rows


def selective(manifest,data,need_cal,need_test,seed=42,workers=12,annotations=None,archive=None):
    # Explicit old inputs remain available, but never silently fall back to 19 GB
    # or an endpoint with a failed TLS certificate.
    if annotations is not None or archive is not None:
        return _legacy_selective(manifest,data,need_cal,need_test,seed,workers,annotations,archive)
    return parquet_selective(manifest,data,need_cal,need_test,seed)

def case_plan(original,extra,conditions=('clean','N02','R02')):
    return [(h,tuple(conditions)) for h in original]+[(h,('clean',)) for h in extra]

def coverage_plan(plan,conditions=('clean','N02','R02')):
    return {c:[sum(c in cases and h['split']==s for h,cases in plan) for s in ('negative_calibration','negative_test')] for c in conditions}
