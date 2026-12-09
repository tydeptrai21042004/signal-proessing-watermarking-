"""Orthogonal 16x16 local Fourier chart, with fixed mode-homogeneous banks.

The packed array has the same indexing interface as the global chart, but
column 0 is unused and column 256 is NOT a global Nyquist column. Every
packed complex entry represents two independent real degrees of freedom.
No process-wide FFT monkeypatching is used.
"""
from functools import lru_cache
import numpy as np
from scipy.fft import fft2, ifft2

# Frozen development-only ratios from the previous mf_16 pilot (four skimage
# development pictures). They are coordinate units, not per-host parameters.
MODE_UNIT_RATIOS = (0.3274924419479916, 0.6337509541611296,
    0.4800441553782885, 0.6911844366385856, 0.893925270166687,
    0.8211390875136986, 0.5081981736500254, 0.6222159153051835)
B=16; K=32; NB=K*K
A=np.arange(B*B); I,J=np.divmod(A,B); PARTNER=((-I)%B)*B+(-J)%B
IDS=A[A<PARTNER]; REAL=A[A==PARTNER]; NC=len(IDS); NR=len(REAL)//2
RANK=np.argsort(np.minimum(IDS//B,B-IDS//B)**2+np.minimum(IDS%B,B-IDS%B)**2,kind='stable')

@lru_cache(maxsize=1)
def order():
    from .proposal import _CARRIERS,_REFS,_REF_GROUP,_EDGES,_radius
    bank=np.r_[_CARRIERS,_REFS]
    dest=bank[:,0]*256+bank[:,1]-1
    groups=np.r_[np.searchsorted(_EDGES,_radius(_CARRIERS)),_REF_GROUP]
    rng=np.random.default_rng(152); rank=RANK.copy(); offset=0; perm=rng.permutation(NB)
    chosen=[]; dd=[]
    for group in range(8):
        d=dest[groups==group]; n=len(d)
        if n>NB: raise ValueError('Mode plane too small')
        if offset+n>NB:
            offset=0; perm=rng.permutation(NB); rank=np.roll(rank,-1)
        chosen.extend((perm[offset:offset+n]*NC+rank[0]).tolist()); dd.extend(d.tolist()); offset+=n
    used=np.asarray(chosen); dest=np.asarray(dd); result=np.empty(512*256,int)
    result[dest]=used
    result[np.setdiff1d(np.arange(len(result)),dest)]=np.setdiff1d(np.arange(len(result)),used)
    if len(np.unique(result))!=len(result): raise AssertionError('Nonbijective packing')
    result.setflags(write=False)
    return result

def forward(x, **kwargs):
    f=fft2(x.reshape(K,B,K,B).transpose(0,2,1,3).reshape(NB,B,B),norm='ortho',workers=1).reshape(NB,-1)
    r=f[:,REAL].real
    a=np.r_[f[:,IDS].ravel(),((r[:,::2]+1j*r[:,1::2])/np.sqrt(2)).ravel()]
    out=np.zeros((512,257),dtype=a.dtype); out[:,1:]=a[order()].reshape(512,256)
    return out

def inverse(z, **kwargs):
    v=np.empty(512*256,dtype=z.dtype); v[order()]=z[:,1:].ravel()
    f=np.zeros((NB,B*B),dtype=v.dtype); c=v[:NB*NC].reshape(NB,NC)
    f[:,IDS]=c; f[:,PARTNER[IDS]]=c.conj()
    r=v[NB*NC:].reshape(NB,NR); f[:,REAL[::2]]=r.real*np.sqrt(2); f[:,REAL[1::2]]=r.imag*np.sqrt(2)
    return ifft2(f.reshape(NB,B,B),norm='ortho',workers=1).real.reshape(K,K,B,B).transpose(0,2,1,3).reshape(512,512)
