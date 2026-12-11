"""CJ-PSSP: codec-aware joint integer safe-set projection, 4096 raw bits.

Derived from the measured development prototype. All configuration is public.
The decoder never accepts host pixels, message bits, attack type or attack parameters.
Fixed-sum pixel allocation is exact; the joint channel-sum candidate search is not
an exhaustive integer optimizer. Images are RGB uint8, 512 x 512 x 3.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import numpy as np
import cv2

SIZE, BLOCK, LENGTH = 512, 8, 4096
METHOD_ID = 'cj_pssp'
ACCESS = 'blind_public_parameters'
_l = np.array([.299, .587, .114]); _l /= np.linalg.norm(_l)
_c = np.array([1., -1., 0.]); _c -= _l * (_c @ _l); _c /= np.linalg.norm(_c)
B = np.stack([_l, _c])
U = np.random.default_rng(911).uniform(0, 1, (64, 64))
DITHER = np.stack([(U.ravel()-.5)*.25, U.ravel()], axis=1)
PERIOD = np.array([16/np.linalg.norm([.299,.587,.114]), 3.2*np.sqrt(32)])
HALF_WIDTH = np.array([.35,.30])
NORMALS = np.vstack([np.eye(3), B/8])
TRIPLES = tuple((i, np.linalg.inv(NORMALS[list(i)]).T) for i in combinations(range(5),3) if abs(np.linalg.det(NORMALS[list(i)]))>1e-8)
PERM = np.random.default_rng(39).permutation(64)

@dataclass(frozen=True)
class Profile:
    """Frozen defaults reproduce the prototype; no per-image target PSNR."""
    period: tuple = tuple(PERIOD.tolist())
    half_width: tuple = tuple(HALF_WIDTH.tolist())
    registration: bool = True
    registration_gain: float = .035
    coverage_penalty: float = .03
    chunk_size: int = 512
    fusion: bool = True
    def __post_init__(self):
        p=np.asarray(self.period,float); h=np.asarray(self.half_width,float)
        if p.shape!=(2,) or h.shape!=(2,) or not np.all(np.isfinite(p)) or not np.all(np.isfinite(h)) or np.any(p<=0) or np.any(h<0) or np.any(h>=.5):
            raise ValueError('Invalid public safe-set profile')
        if self.chunk_size<=0 or self.registration_gain<0 or self.coverage_penalty<0: raise ValueError('Invalid solver configuration')
DEFAULT = Profile()

def _image(x):
    x=np.asarray(x)
    if x.shape!=(512,512,3) or x.dtype!=np.uint8:
        raise ValueError('Expected 512 x 512 x 3 RGB uint8; normalize receiver input externally')
    return x

def _bits(b):
    b=np.asarray(b)
    if b.size!=LENGTH or not np.all((b==0)|(b==1)): raise ValueError('Expected exactly 4096 binary information bits')
    return b.reshape(-1).astype(np.int16)

def groups(x):
    return _image(x).reshape(64,8,64,8,3).transpose(0,2,4,1,3).reshape(LENGTH,3,64).astype(np.int16)

def ungroup(q):
    return q.reshape(64,64,3,8,8).transpose(0,3,1,4,2).reshape(512,512,3).astype(np.uint8)

def measure(x):
    return groups(x).sum(axis=2) @ B.T / 8

def allocate_integer(orig, displacement):
    """Exact minimum squared energy for feasible fixed channel sums, including saturation.
    For each coordinate, unit increases have marginal costs 1,3,5,... .
    """
    orig=np.asarray(orig,dtype=np.int16); need=np.asarray(displacement,dtype=np.int32)
    if orig.ndim!=3 or orig.shape[1:]!=(3,64) or need.shape!=orig.shape[:2]: raise ValueError('Invalid group shape')
    direction=np.sign(need)[:,:,None]; count=np.abs(need).copy()
    cap=np.where(direction>0,255-orig,np.where(direction<0,orig,0))
    if np.any(count>cap.sum(axis=2)): raise ValueError('Infeasible prescribed channel sum')
    inc=np.zeros_like(orig)
    for _ in range(255):
        if not count.any(): break
        avail=(cap>inc)[:,:,PERM]; take=avail & (np.cumsum(avail,axis=2)<=count[:,:,None]); inc[:,:,PERM]+=take; count-=take.sum(axis=2)
    if count.any(): raise ArithmeticError('Integer allocation did not realize requested sum')
    return (orig+direction*inc).astype(np.int16)

def _project(orig,b,dither,profile):
    """Prototype vertex enumeration on linear-cost regions and safe slabs."""
    p=np.asarray(profile.period); h=np.asarray(profile.half_width)
    sums=orig.sum(2).astype(float); z=sums@B.T/8; a=z/p-dither; m=b[:,None]; k=m+2*np.rint((a-m)/2)
    lower=p*(dither+k-h)-z+.10; upper=p*(dither+k+h)-z-.10
    # For the point-coset control allow the closest realizable lattice neighbourhood.
    narrow=h*p<.10; lower[:,narrow]=p[narrow]*(dither[:,narrow]+k[:,narrow])-z[:,narrow]-.10; upper[:,narrow]=lower[:,narrow]+.20
    maxd=512; rr=np.arange(maxd+1,dtype=np.int32); costs=[]; kinks=[]
    for sign in (-1,1):
        cap=orig if sign<0 else 255-orig
        avail=np.stack([(cap>=j).sum(2) for j in range(1,13)],axis=-1).astype(np.int32)
        cum=np.cumsum(avail,axis=-1); energy=np.zeros((len(sums),3,maxd+1),np.int32); prev=np.zeros((len(sums),3),np.int32)
        for lev in range(12):
            energy+=np.minimum(np.maximum(rr-prev[:,:,None],0),avail[:,:,lev,None])*(2*lev+1); prev=cum[:,:,lev]
        energy[rr[None,None,:]>prev[:,:,None]]=30000
        costs.append(energy); kinks.append(cum[:,:,:3]*sign)
    vals=[np.concatenate([kinks[0][:,j,:],np.zeros((len(sums),1)),kinks[1][:,j,:]],axis=1) for j in range(3)]+[np.stack([lower[:,j],upper[:,j]],axis=1) for j in range(2)]
    best=np.full(len(sums),np.inf); out=np.zeros_like(sums,dtype=int); ix=np.arange(len(sums))[:,None]; jc=np.arange(3)[None,:]
    for inds,inv in TRIPLES:
        for picks in product(*(range(vals[i].shape[1]) for i in inds)):
            d0=np.rint(np.stack([vals[i][:,v] for i,v in zip(inds,picks)],axis=1)@inv).astype(int)
            ad=np.abs(d0); zd=d0@B.T/8
            ok=(np.max(ad,axis=1)<=maxd)&np.all((sums+d0>=0)&(sums+d0<=16320),axis=1)&np.all((zd>=lower-.09)&(zd<=upper+.09),axis=1)
            ad=np.minimum(ad,maxd); lookup=np.where(d0<0,costs[0][ix,jc,ad],costs[1][ix,jc,ad]); ok &= np.all(lookup<30000,axis=1)
            cost=lookup.sum(1); good=ok&(cost<best); out[good]=d0[good]; best[good]=cost[good]
    # For uncommon inaccessible primary cells, use the prototype's nearby-coset fallback.
    bad=~np.isfinite(best)
    for idx in np.flatnonzero(bad):
        base=sums[idx]; target=p*(dither[idx]+k[idx]+np.clip(a[idx]-k[idx],-h,h)); q=base.copy()
        for _ in range(12): q=np.clip(np.rint(q+8*(target-q@B.T/8)@B),0,16320)
        if not np.all(np.rint(q@B.T/8/p-dither[idx]).astype(int)%2==b[idx]):
            chosen=None
            for k0,k1 in product((-2,0,2),repeat=2):
                target=p*(dither[idx]+k[idx]+np.array([k0,k1])); cand=base.copy()
                for _ in range(25): cand=np.clip(np.rint(cand+8*(target-cand@B.T/8)@B),0,16320)
                if np.all(np.rint(cand@B.T/8/p-dither[idx]).astype(int)%2==b[idx]):
                    candidate_d=np.rint(cand-base).astype(int)
                    candidate_pixels=allocate_integer(orig[idx:idx+1],candidate_d[None,:])
                    cost=int(np.sum((candidate_pixels.astype(np.int32)-orig[idx:idx+1])**2))
                    if chosen is None or cost<chosen[0]: chosen=(cost,cand)
            if chosen is not None: q=chosen[1]
        out[idx]=np.rint(q-base).astype(int)
    return out,int(bad.sum())

def embed(host, payload, profile=DEFAULT):
    """Return (RGB image, diagnostics). Never omit a case for weak PSNR/BER."""
    x=_image(host); b=_bits(payload); orig=groups(x); ds=[]; fallback=0
    for start in range(0,LENGTH,profile.chunk_size):
        sl=slice(start,start+profile.chunk_size); d,n=_project(orig[sl],b[sl],DITHER[sl],profile); ds.append(d); fallback+=n
    d=np.concatenate(ds); y=ungroup(allocate_integer(orig,d)); q=measure(y)/np.asarray(profile.period)-DITHER
    r,_,_=harmonic_decode(q); err=int(np.count_nonzero(r!=b)); channels=np.count_nonzero(np.rint(q).astype(int)%2!=b[:,None],axis=0)
    e=y.astype(np.int32)-x.astype(np.int32); sse=int(np.sum(e*e,dtype=np.int64)); psnr=float(10*np.log10(255**2*x.size/sse)) if sse else float('inf')
    # Actual clean coordinate feasibility, separately from full decoder recovery.
    residual=np.abs(q-np.rint(q)); violations=int(np.count_nonzero((residual>np.asarray(profile.half_width)+1e-9)|(np.rint(q).astype(int)%2!=b[:,None])))
    return y, {'method':METHOD_ID,'safe_set_violation_count':violations,'realized_allocation_energy':sse,'fixed_sum_allocation_exact':True,'fallback_blocks':fallback,'clean_errors_identity':err,'clean_exact_identity':err==0,'channel_clean_errors':channels.tolist(),'rgb_sse':sse,'psnr':psnr,'payload_bits':LENGTH,'carrier_coordinates':2*LENGTH,'global_optimum_certified':False}

def harmonic_decode(q, valid=None, fusion=True):
    q=np.asarray(q,float); valid=np.ones(len(q),bool) if valid is None else np.asarray(valid,bool).ravel()
    if not valid.any(): raise ValueError('No valid decoder blocks')
    f=np.cos(2*np.pi*q[valid]).mean(0); s=np.cos(4*np.pi*q[valid]).mean(0)
    w=np.maximum(f*f+(s*s if fusion else 0)-(2 if fusion else 1)/valid.sum(),1e-8)
    return (np.cos(np.pi*q)@w<0).astype(np.uint8),w,(f,s)

@lru_cache(maxsize=1)
def _search_grid():
    center=255.5
    D=[('identity',np.array([[1,0,0],[0,1,0]],np.float32))]
    for a in np.arange(-12,12.001,.25):
        if abs(a)>1e-8: D.append(('rotate',cv2.getRotationMatrix2D((center,center),float(a),1).astype(np.float32)))
    for s in np.arange(-.12,.1201,.0025):
        if abs(s)>1e-8: D.append(('shear',np.array([[1,s,-s*center],[0,1,0]],np.float32)))
    for c in range(1,80):
        scale=512/(512-2*c); D.append(('crop',np.array([[scale,0,-c*scale+(scale-1)/2],[0,scale,-c*scale+(scale-1)/2]],np.float32)))
    for tx in range(-28,29):
        for ty in range(-28,29):
            if tx or ty: D.append(('shift',np.array([[1,0,tx],[0,1,ty]],np.float32)))
    return tuple(D)

def _register(y,profile):
    # Same opponent second-harmonic search used in the geometric prototype.
    field=np.einsum('ijk,k->ij',y.astype(np.float32),B[1].astype(np.float32))*8/profile.period[1]
    f=cv2.boxFilter(field,-1,(8,8)); cx,cy=np.meshgrid(np.arange(64,dtype=np.float32)*8+4,np.arange(64,dtype=np.float32)*8+4)
    grid=_search_grid(); scores=[]
    for _,M in grid:
        px=M[0,0]*(cx-.5)+M[0,1]*(cy-.5)+M[0,2]+.5; py=M[1,0]*(cx-.5)+M[1,1]*(cy-.5)+M[1,2]+.5
        ok=(px>=4)&(px<=508)&(py>=4)&(py<=508)
        q=cv2.remap(f,px,py,cv2.INTER_LINEAR)
        scores.append(float(-np.cos(4*np.pi*(q-U))[ok].mean()-profile.coverage_penalty*(1-ok.mean())))
    ids=np.argpartition(scores,-8)[-8:].tolist()+[0]; best=None; identity=None; mask=np.ones((512,512),np.float32)
    for i in ids:
        typ,M=grid[i]; q=cv2.warpAffine(field,M,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        z=cv2.resize(q,(64,64),interpolation=cv2.INTER_AREA); m=cv2.warpAffine(mask,M,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
        valid=cv2.resize(m,(64,64),interpolation=cv2.INTER_AREA)>.99
        score=float(-np.cos(4*np.pi*(z-U))[valid].mean()-profile.coverage_penalty*(1-valid.mean()))
        candidate=(score,z,typ,M,valid)
        if i==0: identity=candidate
        if best is None or score>best[0]: best=candidate
    # Multiple-search correction under the ideal independent uniform-phase null.
    # This is a decoder decision rule, not an experimental acceptance gate.
    # Real host phases are correlated; empirical false-alignment testing is needed.
    n=max(1,int(best[4].sum())); null_floor=np.sqrt(2*np.log(len(grid)/.01)/n)
    if best[0]<max(identity[0]+profile.registration_gain,null_floor): best=identity
    return best,identity[0]

def extract(received, profile=DEFAULT):
    """One unconditional blind decoder. Returns all 4096 hard estimates plus coverage.

    Both identity and registered images use the same harmonic decoder. Registration uses the public opponent score. Missing
    blocks still count in ordinary BER; valid_mask is additionally reported.
    This combined decision path is new relative to the separate prototype tests.
    """
    y=_image(received); q=measure(y)/np.asarray(profile.period)-DITHER
    r,w,_=harmonic_decode(q,fusion=profile.fusion); meta={'alignment':'identity','coverage':1.,'valid_mask':np.ones(LENGTH,bool),'weights':w.tolist(),'score':None,'identity_score':None}
    if profile.registration:
        (score,z,typ,M,valid),identity=_register(y,profile)
        meta.update(alignment=typ,coverage=float(valid.mean()),valid_mask=valid.ravel(),score=score,identity_score=identity,warp=M.tolist())
        if typ!='identity':
            aligned=cv2.warpAffine(y,M,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            qa=measure(aligned)/np.asarray(profile.period)-DITHER
            r,w,_=harmonic_decode(qa,valid.ravel(),fusion=profile.fusion)
            meta['weights']=w.tolist()
            # Missing blocks are retained in ordinary BER, never excluded.

    return r,meta
