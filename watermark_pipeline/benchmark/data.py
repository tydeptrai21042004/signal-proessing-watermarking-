"""Deterministic host-disjoint splits from bundled hosts and official archives."""
from pathlib import Path
from urllib.request import Request, urlopen
import shutil,time
from http.client import HTTPException
import hashlib,json,zipfile
import numpy as np
from PIL import Image, ImageOps
from watermark_pipeline.shared.io import load_watermark_binary

SOURCES={'div2k':'https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip','coco':'https://images.cocodataset.org/zips/val2017.zip'}

# The mirror is pinned to a revision and verified against the official COCO
# val2017.zip checksum recorded by TensorFlow Datasets.
COCO_MIRROR = ('https://huggingface.co/datasets/pcuenq/coco-2017-mirror/resolve/'
               'fbbee70f52f540987cca6936c9f1d7b1ff969ad1/val2017.zip')
COCO_BYTES = 815585330
COCO_SHA256 = '4f7e2ccb2866ec5041993c9cf2a952bbed69647b115d0f74da7ce8f4bef82f05'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _valid_archive(name, path):
    if not path.is_file():
        return False
    try:
        if name == 'coco':
            if path.stat().st_size != COCO_BYTES or sha(path) != COCO_SHA256:
                return False
        with zipfile.ZipFile(path) as archive:
            return any(Path(n).suffix.lower() in {'.png', '.jpg', '.jpeg'}
                       for n in archive.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def _download(url, target):
    request = Request(url, headers={'User-Agent': 'PSSP-dataset-downloader/1.0'})
    # Keep the default TLS certificate and hostname checks enabled.
    with urlopen(request, timeout=90) as response, target.open('wb') as stream:
        shutil.copyfileobj(response, stream, length=1024 * 1024)


def ensure_archive(name, archive):
    archive = Path(archive)
    if _valid_archive(name, archive):
        print(f'Reusing verified {name} archive: {archive}', flush=True)
        return archive
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix('.part')
    partial.unlink(missing_ok=True)
    urls = (COCO_MIRROR, SOURCES[name]) if name == 'coco' else (SOURCES[name],)
    errors = []
    for url in urls:
        for attempt in range(1, 3):
            try:
                print(f'Downloading {name} (attempt {attempt}): {url}', flush=True)
                _download(url, partial)
                if not _valid_archive(name, partial):
                    raise ValueError('Invalid ZIP or archive checksum/size mismatch')
                partial.replace(archive)
                print(f'Archive verified: {archive}', flush=True)
                return archive
            except (OSError, ValueError, zipfile.BadZipFile, HTTPException) as exc:
                errors.append(f'{url} (attempt {attempt}): {exc}')
                print(f'Download failed: {exc}', flush=True)
            finally:
                partial.unlink(missing_ok=True)
            if attempt < 2:
                time.sleep(2)
    raise RuntimeError(f'Could not obtain {name} archive: ' + '; '.join(errors))

def host_image(path):
    with Image.open(path) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        return np.array(ImageOps.fit(im,(512,512),method=Image.Resampling.LANCZOS))

def prepare(root,output,download=False,negatives=1000,seed=42,dev_per_source=20,test_per_source=50):
    root=Path(root); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    records=[]; seen=set(); rng=np.random.default_rng(seed)
    def add(dataset,path,split):
        digest=sha(path); pixel=hashlib.sha256(host_image(path).tobytes()).hexdigest()
        if pixel in seen: return False
        seen.add(pixel); records.append({'id':dataset+'_'+Path(path).stem,'dataset':dataset,'path':str(Path(path).resolve()),'split':split,'sha256':digest,'pixel_sha256':pixel}); return True
    for p in sorted((root/'data/host').glob('*')):
        if p.suffix.lower() in {'.bmp','.png','.jpg','.jpeg'} and p.stem.lower()!='lenna': add('bundled',p,'test')
    if download:
        for name,url in SOURCES.items():
            archive=out/(name+'.zip'); d=out/name; d.mkdir(exist_ok=True)
            ensure_archive(name,archive)
            counts={'development':dev_per_source,'test':test_per_source}
            if name=='coco':
                ncal=1100 if negatives==4900 else negatives//2
                counts.update(negative_calibration=ncal,negative_test=negatives-ncal)
            with zipfile.ZipFile(archive) as z:
                members=sorted(n for n in z.namelist() if Path(n).suffix.lower() in {'.png','.jpg','.jpeg'} and not n.startswith('__MACOSX'))
                order=iter(rng.permutation(members))
                for split,count in counts.items():
                    n=0
                    while n<count:
                        try: member=next(order)
                        except StopIteration: raise RuntimeError(f'Insufficient {name} images for {split}')
                        p=d/Path(member).name
                        if not p.exists(): p.write_bytes(z.read(member))
                        n+=int(add(name,p,split))
    else:
        # Explicit local pilot: disjoint but not publication-sized; never pretend full data.
        originals=records[:]; records=[]; seen.clear()
        for i,r in enumerate(originals): add('bundled',r['path'], 'development' if i<3 else 'negative_calibration' if i==3 else 'negative_test' if i==4 else 'test')
    manifest={'seed':seed,'mode':'expanded' if download else 'local_pilot','hosts':records,'source_urls':SOURCES if download else {},'payload_protocol':PAYLOAD_PROTOCOL,'watermarks':payload_manifest(root)}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)); return manifest

WATERMARK_FILES = (('logo1', 'Cc.logo.circle.png'), ('logo2', 'wm.png'))
PAYLOAD_PROTOCOL = 'original_two_logos_v1'

def payloads(root, host_id=None, seed=42, all_patterns=False):
    """The two repository watermark assets; no synthetic substitutes.

    Legacy arguments remain accepted for callers but requesting extra patterns
    is an error. The identifiers and bytes are independent of host and seed.
    """
    if all_patterns:
        raise ValueError('Only the two original manuscript watermark assets are supported')
    result=[]
    for label, name in WATERMARK_FILES:
        path=Path(root)/'data'/'watermark'/name
        if not path.is_file(): raise FileNotFoundError(path)
        wm=load_watermark_binary(path)
        if wm.shape!=(64,64) or not np.all((wm==0)|(wm==255)) or len(np.unique(wm))!=2:
            raise ValueError(f'Invalid binary watermark: {path}')
        result.append((label,wm))
    if np.array_equal(result[0][1],result[1][1]): raise ValueError('Duplicate watermark bitmaps')
    return result

def payload_manifest(root):
    return [{'id':label,'file':name,'file_sha256':sha(Path(root)/'data'/'watermark'/name),
             'watermark_sha256':hashlib.sha256(np.packbits(wm.ravel()>0).tobytes()).hexdigest(),
             'payload_bits':wm.size} for (label,name),(_,wm) in zip(WATERMARK_FILES,payloads(root))]
