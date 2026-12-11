"""The sole production proposal. Historical proposal.py is not registered."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import numpy as np
from . import cj_pssp as cj
from .attacks import normalize

class Profile:
    def __init__(self, period=None, half_width=None, registration=True, registration_gain=.035,
                 coverage_penalty=.03, chunk_size=512, fusion=True, metadata=None):
        self.core=cj.Profile(tuple(period or cj.DEFAULT.period), tuple(half_width or cj.DEFAULT.half_width),
                            registration, registration_gain, coverage_penalty, chunk_size, fusion)
        self.metadata=dict(metadata or {})
    def as_dict(self): return {**asdict(self.core), 'metadata':self.metadata}
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text()))
    def modified(self, **kw): return Profile(**{**self.as_dict(),**kw})

class Proposal:
    method_id='proposal'; name='CJ-PSSP'; is_blind=True
    def __init__(self,profile=None): self.profile=profile or Profile(); self.last_audit={}; self.last_decode={}
    def embed(self,host,wm):
        marked,self.last_audit=cj.embed(normalize(host),(np.asarray(wm).ravel()>0).astype(np.uint8),self.profile.core)
        return marked,None
    def extract(self,image,key=None,*,host_rgb=None):
        if key is not None: raise ValueError('CJ-PSSP has no detector key')
        bits,info=cj.extract(normalize(image),self.profile.core)
        self.last_decode={'registration_alignment':info['alignment'],'registration_coverage':info['coverage'],'registration_score':info['score'],'registration_identity_score':info['identity_score'],'harmonic_weights':info['weights']}
        return (bits.reshape(64,64)*255).astype(np.uint8)

def gate_policy(): return 'measurement_only_no_scientific_acceptance_gates'
def calibrate(hosts,engine,seed=42,**kwargs):
    # Freeze the experimentally developed public profile; no test-image tuning.
    if not hosts: raise ValueError('No development hosts')
    return Profile(metadata={'proposal':'CJ-PSSP','selection_policy':'frozen_prototype_defaults','dev_validation_indices':list(range(len(hosts))), 'validation':'No superiority claim; development and held-out evidence recorded separately.'})
