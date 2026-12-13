"""One ranked proposal: JA-SPSSP (CLI compatibility alias ja_pssp).
Research keys are reproducible and public by default, NOT deployment secrets.
A caller must provide the 128-bit asset nonce to the keyed blind receiver.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
from functools import lru_cache
import hashlib,hmac,struct,os,json
import numpy as np
from .ja_pssp import JourneyProjection
from .attacks import normalize

PERIODS=(25.224,)*4
ALGORITHM='ja_spssp_v2'

def research_key():
    v=os.environ.get('PSSP_SECRET_KEY_HEX')
    k=bytes.fromhex(v) if v else hashlib.sha256(b'JA-PSSP research test key 1').digest()
    if len(k)!=32:raise ValueError('PSSP_SECRET_KEY_HEX must encode exactly 32 bytes')
    return k

def key_fingerprint():return hashlib.sha256(research_key()).hexdigest()

def benchmark_nonce(host,wm=None):
    # Reproducible benchmark-only asset identifier; deployment uses random nonces.
    h=hashlib.sha256(b'JA-SPSSP/benchmark-asset/v2/'+np.ascontiguousarray(host).tobytes())
    if wm is not None:h.update(np.packbits(np.asarray(wm).ravel()>0).tobytes())
    return h.digest()[:16]

def stream(key,label,n):
    return b''.join(hmac.digest(key,b'JA-SPSSP/v2/'+label+struct.pack('>I',i),'sha256') for i in range((n+31)//32))[:n]

@lru_cache(maxsize=32)
def phase(key,nonce):
    derived=hmac.digest(key,b'asset/'+nonce,'sha256')
    u=np.frombuffer(stream(derived,b'dither',4096*8),dtype='>u8')
    u=(u>>11).astype(float)/2**53-.5
    mask=np.unpackbits(np.frombuffer(stream(derived,b'bit-mask',512),dtype=np.uint8)).astype(bool)
    u.setflags(write=False);mask.setflags(write=False)
    return u,mask

@dataclass(frozen=True)
class Core:
    period:tuple=PERIODS
    half_width:float=.1
    registration:bool=True
    attenuation:bool=True
    block_size:int=16
    keyed:bool=True

class Profile:
    def __init__(self,period=None,half_width=.1,registration=True,attenuation=True,block_size=16,keyed=True,metadata=None,algorithm=ALGORITHM):
        if algorithm!=ALGORITHM:raise ValueError('Incompatible proposal profile: start a new result directory')
        n=int(block_size);p=tuple(float(v) for v in (PERIODS if period is None else period))
        if n not in (16,32) or len(p)!=(n//8)**2 or not np.all(np.isfinite(p)) or min(p)<=0:raise ValueError('Invalid block/period configuration')
        if not 0<=half_width<.5:raise ValueError('Invalid safe-set width')
        self.core=Core(p,float(half_width),registration,attenuation,n,keyed);self.metadata=dict(metadata or {})
    def as_dict(self):return {**asdict(self.core),'algorithm':ALGORITHM,'metadata':self.metadata}
    @classmethod
    def load(cls,path):return cls(**json.loads(Path(path).read_text()))
    def modified(self,**kw):return Profile(**{**self.as_dict(),**kw})

class Proposal:
    method_id='proposal';name='JA-SPSSP';is_blind=True
    def __init__(self,profile=None,secret=None):
        self.profile=profile or Profile();self.last_audit={};self.last_decode={};self.secret=research_key() if secret is None else bytes(secret)
        if len(self.secret)!=32:raise ValueError('32-byte key required')
        c=self.profile.core;self.model=JourneyProjection(c.block_size,c.period,c.half_width,c.registration,c.attenuation)
        self.public_u=self.model.u.copy();self.mask=np.zeros(4096,bool)
    def bind(self,nonce):
        if self.profile.core.keyed:
            if not isinstance(nonce,bytes) or len(nonce)!=16:raise ValueError('Explicit 16-byte asset nonce required')
            u,self.mask=phase(self.secret,nonce);self.model.u=u.reshape(self.public_u.shape)
        else:self.model.u=self.public_u;self.mask=np.zeros(4096,bool)
    def embed(self,host,wm,*,nonce=None):
        x=normalize(host);bits=np.asarray(wm).ravel()>0
        if bits.size!=4096:raise ValueError('4096 bits required')
        # Deterministic only to permit reproducible benchmark/resume. Use a random
        # nonce and actual secret in application code, never the research key.
        nonce=benchmark_nonce(x,wm) if nonce is None else nonce
        self.bind(nonce);encoded=bits^self.mask;marked=self.model.embed(x,encoded)
        z=self.model.coords(marked);q=z/self.model.d-self.model.u;m=encoded.reshape(q.shape);nearest=m+2*np.rint((q-m)/2);err=np.abs(q-nearest)
        self.last_audit={'rgb_sse':int(np.sum((marked.astype(np.int32)-x)**2,dtype=np.int64)),
            'safe_set_violation_count':int(np.count_nonzero(err>self.profile.core.half_width+1e-7)),
            'clean_errors_identity':int(np.count_nonzero((np.cos(np.pi*q)<0)!=m)),
            'min_identity_margin':float(np.min(.5-err)),
            'realized_target_coordinate_rmse':float(np.sqrt(np.mean((z-self.model.target)**2))),
            'integer_realization_passes':3,'asset_nonce':nonce.hex()}
        return marked,nonce
    def identity_extract(self,image,nonce):
        self.bind(nonce);q=self.model.coords(normalize(image))/self.model.d-self.model.u
        return (((np.cos(np.pi*q)<0).ravel()^self.mask).reshape(64,64)*255).astype(np.uint8)
    def extract(self,image,key=None,*,host_rgb=None):
        self.bind(key);bits,score,a,sx,sy,tt=self.model.decode(np.asarray(image))
        self.last_decode={'registration_alignment':json.dumps(self.model.alignment),'registration_coverage':self.model.coverage,'registration_score':float(score),'registration_identity_score':self.model.identity_score,'registration_scale_x':float(sx),'registration_scale_y':float(sy),'photometric_gain':float(a),'spectral_attenuation':float(tt)}
        return ((bits^self.mask).reshape(64,64)*255).astype(np.uint8)

def gate_policy():return 'measurement_only_no_scientific_acceptance_gates'

def calibrate(hosts,engine,seed=42,watermarks=None,**kwargs):
    if not hosts:raise ValueError('No development hosts')
    if watermarks is None:
        from .data import payloads
        watermarks=[w for _,w in payloads(Path(__file__).resolve().parents[2])]
    from watermark_pipeline.shared.metrics import psnr,ber
    pairs=[(x,w) for x in hosts for w in watermarks];points={};trials=[]
    for target in (35,40,45,50):
        d=PERIODS[0]*10**((50-target)/20); best=None
        for _ in range(7):
            m=Proposal(Profile(period=[d]*4));qs=[];errs=[]
            for x,w in pairs:
                y,k=m.embed(x,w);qs.append(psnr(x,y));errs.append(ber(w,m.identity_extract(y,k)))
            row={'period':[d]*4,'dev_psnr':float(np.mean(qs)),'dev_min_psnr':float(np.min(qs)),'dev_clean_ber':float(np.mean(errs)),'dev_host_payload_pairs':len(pairs)};trials.append({'target':target,**row})
            if best is None or abs(row['dev_psnr']-target)<abs(best['dev_psnr']-target):best=row
            if abs(row['dev_psnr']-target)<=.08:break
            d=float(np.clip(d*10**((row['dev_psnr']-target)/20),.1,1000))
        points[str(target)]={**best,'supported_on_development':abs(best['dev_psnr']-target)<=.5,'quality_supported':abs(best['dev_psnr']-target)<=.5,'clean_recovery_supported':best['dev_clean_ber']<=.001,'selection_policy':'development_mean_psnr_only; identity clean BER reported separately'}
    return Profile(period=points['50']['period'],metadata={'proposal':'JA-SPSSP','selection_policy':'development mean PSNR calibration','proposal_operating_points':points,'proposal_calibration_trials':trials,'dev_validation_indices':list(range(len(hosts))),'key_fingerprint':key_fingerprint(),'key_scope':'research key is public unless PSSP_SECRET_KEY_HEX supplied; nonce is required','validation':'Measured development fidelity; not a superiority or runtime certificate.'})
