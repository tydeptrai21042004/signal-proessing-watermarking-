"""Only ranked proposal: JA-PSSP. CJ-PSSP is historical."""
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import numpy as np
from .ja_pssp import JourneyProjection, PERIODS
from .attacks import normalize

@dataclass(frozen=True)
class Core:
    period: tuple = PERIODS
    half_width: float = .1
    registration: bool = True
    attenuation: bool = True

class Profile:
    def __init__(self, period=None, half_width=.1, registration=True, attenuation=True, metadata=None, algorithm='ja_pssp_v1'):
        if algorithm != 'ja_pssp_v1': raise ValueError('Incompatible proposal profile')
        p=tuple(float(v) for v in (PERIODS if period is None else period))
        if len(p)!=16 or not np.all(np.isfinite(p)) or min(p)<=0: raise ValueError('16 positive finite periods required')
        if not 0<=half_width<.5: raise ValueError('Invalid safe-set width')
        self.core=Core(p,float(half_width),registration,attenuation)
        self.metadata=dict(metadata or {})
    def as_dict(self): return {**asdict(self.core),'algorithm':'ja_pssp_v1','metadata':self.metadata}
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text()))
    def modified(self,**kw): return Profile(**{**self.as_dict(),**kw})

class Proposal:
    method_id='proposal'; name='JA-PSSP'; is_blind=True
    def __init__(self,profile=None):
        self.profile=profile or Profile(); self.last_audit={}; self.last_decode={}
        c=self.profile.core
        self.model=JourneyProjection(32,c.period,c.half_width,c.registration,c.attenuation)
    def embed(self,host,wm):
        x=normalize(host); bits=np.asarray(wm).ravel()>0
        if bits.size!=4096: raise ValueError('4096 bits required')
        marked=self.model.embed(x,bits)
        z=self.model.coords(marked); q=z/self.model.d-self.model.u; m=bits.reshape(q.shape)
        nearest=m+2*np.rint((q-m)/2)
        err=np.abs(q-nearest)
        self.last_audit={'rgb_sse':int(np.sum((marked.astype(np.int32)-x)**2,dtype=np.int64)),
            'safe_set_violation_count':int(np.count_nonzero(err>self.profile.core.half_width+1e-7)),
            'clean_errors_identity':int(np.count_nonzero((np.cos(np.pi*q)<0)!=m)),
            'min_identity_margin':float(np.min(.5-err)),
            'realized_target_coordinate_rmse':float(np.sqrt(np.mean((z-self.model.target)**2))),
            'integer_realization_passes':3}
        return marked,None
    def extract(self,image,key=None,*,host_rgb=None):
        if key is not None: raise ValueError('JA-PSSP requires no detector key')
        bits,score,a,sx,sy,tt=self.model.decode(np.asarray(image))
        self.last_decode={'registration_alignment':f'{sx:.6f},{sy:.6f}','registration_coverage':self.model.coverage,
            'registration_score':float(score),'registration_identity_score':self.model.identity_score,
            'registration_scale_x':float(sx),'registration_scale_y':float(sy),'photometric_gain':float(a),'spectral_attenuation':float(tt)}
        return (bits.reshape(64,64)*255).astype(np.uint8)

def gate_policy(): return 'measurement_only_no_scientific_acceptance_gates'
def calibrate(hosts,engine,seed=42,**kwargs):
    if not hosts: raise ValueError('No development hosts')
    return Profile(metadata={'proposal':'JA-PSSP','selection_policy':'frozen_native_risk32_from_exploratory_evidence','profile_calibration':'four separate skimage photographs, five real codec chains, seed 94; see scripts/reproduce_ja_periods.py','dev_validation_indices':list(range(len(hosts))), 'validation':'Exploratory 8-host evidence only; no full benchmark superiority claim.'})
