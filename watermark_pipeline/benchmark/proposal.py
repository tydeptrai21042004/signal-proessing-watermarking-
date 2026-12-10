"""Public-parameter safe-set projection."""
from dataclasses import dataclass
from pathlib import Path
import json
from copy import deepcopy
import numpy as np
from scipy.fft import rfft2, irfft2, rfft, fft
from .attacks import normalize, normal60, apply_normal
from .workflows import operational24
from .optimization import energy_budget, optimal_margin, optimal_log_margins, integrated_vulnerability, optimal_quadratic_margins
from numba import njit
from .conic import band_projection

L=4096
ROOT3=np.sqrt(3.)
# Fixed disjoint low-frequency reference; 1800 is a coordinate unit, not a
# learned threshold. Rescaling it and all periods/margins equally changes nothing.
REFERENCE_UNIT=1800.
REFERENCE_RADIUS=8
_ry,_rx=np.meshgrid(np.arange(512),np.arange(257),indexing='ij')
_REFERENCE=(_rx>0)&(np.minimum(_ry,512-_ry)**2+_rx**2<=REFERENCE_RADIUS**2)

def reference_scale(s):
    """RMS of untouched Fourier magnitudes in the public reference bank."""
    a=float(np.sqrt(np.mean(np.abs(s[_REFERENCE])**2))/REFERENCE_UNIT)
    # A zero reference has no projective chart; define a finite extension for
    # degenerate negative inputs. Invariance is asserted only for a>0.
    return a if a>0 else 1.

def normalized_coordinates(s,indices):
    return np.abs(s[tuple(np.asarray(indices).T)])/reference_scale(s)

def spectral_energy(s,indices,target):
    """Exact continuous Parseval cost before integer RGB realization."""
    return float(2*reference_scale(s)**2*np.sum((target-normalized_coordinates(s,indices))**2))

def spectrum(image):
    x=np.asarray(image)
    if x.shape!=(512,512,3) or x.dtype!=np.uint8: x=normalize(x)
    return rfft2((x[...,0].astype(np.uint16)+x[...,1]+x[...,2]).astype(np.float64)/ROOT3,norm='ortho',workers=1)

@njit(cache=True)
def _rgb_sum_float32(x):
    out=np.empty(x.shape[:2],np.float32)
    for i in range(x.shape[0]):
        for j in range(x.shape[1]):
            out[i,j]=int(x[i,j,0])+int(x[i,j,1])+int(x[i,j,2])
    return out


def coordinates(image,indices):
    return normalized_coordinates(spectrum(image),indices)

def candidate_bank(count=6600):
    """Exclude DC, Nyquist and self-conjugate columns; one member of each pair."""
    y,x=np.meshgrid(np.arange(512),np.arange(1,256),indexing='ij')
    yy=np.minimum(y,512-y); radius=(yy**2+x**2).ravel()
    eligible=np.flatnonzero(radius>REFERENCE_RADIUS**2)
    order=eligible[np.argsort(radius[eligible],kind='stable')[:count]]
    return np.column_stack((y.ravel()[order],x.ravel()[order]))

# Fixed disjoint layout, identical to the successful bandwise pilot.
_POOL=candidate_bank(6600)
_IS_REF=(_POOL[:,0]+2*_POOL[:,1])%4==0
_CARRIERS=_POOL[~_IS_REF][:L]
_REFS=_POOL[_IS_REF]
def _radius(idx):
    return np.hypot(np.minimum(idx[:,0],512-idx[:,0]),idx[:,1])
_EDGES=np.quantile(_radius(_CARRIERS),np.arange(1,8)/8)
_REF_GROUP=np.searchsorted(_EDGES,_radius(_REFS))
_BAND_REFS=tuple(tuple(_REFS[_REF_GROUP==g].T) for g in range(8))
_BAND_MASK=np.zeros((512,257),bool)
_BAND_MASK[tuple(_REFS.T)]=True

def raw_bands(s):
    return np.array([np.mean(np.abs(s[ix])) for ix in _BAND_REFS])

def scales(s,p):
    if p.metadata.get('chart','global')=='global':
        return np.full(L,reference_scale(s))
    units=p._band_units
    # Finite extension for degenerate reference bands; invariance applies only
    # where the chart is nondegenerate. A tiny positive floor avoids overflow.
    return np.maximum(raw_bands(s)/units,1e-10)[p._band_groups]

def fit_units(hosts):
    ss=[spectrum(x) for x in hosts]
    units=np.median([raw_bands(s)/reference_scale(s) for s in ss],axis=0)
    if not np.all(np.isfinite(units)) or np.any(units<=0):
        raise ValueError('Degenerate development band units')
    return units.tolist()

def project(z,bits,delta,down,up):
    """Nearest nonnegative parity interval; exact for symmetric or asymmetric guards."""
    z=np.asarray(z,float); b=np.asarray(bits,int); d=np.asarray(delta,float)
    lo=-.5+np.asarray(down)/d; hi=.5-np.asarray(up)/d
    if np.any(d<=0) or np.any(lo>hi+1e-14) or np.any(lo<=-.5) or np.any(hi>=.5): raise ValueError('Invalid safe interval')
    x=z/d; qmin=np.ceil((-b-hi)/2).astype(int)
    q0=np.maximum(np.floor((x-b-lo)/2).astype(int),qmin); q1=q0+1
    def cand(q):
        k=b+2*q
        return np.clip(x,np.maximum(0,k+lo),k+hi)
    a,c=cand(q0),cand(q1)
    return np.where(abs(a-x)<=abs(c-x),a,c)*d

def parity(z,delta): return np.floor(np.asarray(z)/delta+.5).astype(np.int64)%2

@dataclass
class Profile:
    indices: np.ndarray
    delta: np.ndarray
    down: np.ndarray
    up: np.ndarray
    metadata: dict
    def __post_init__(self):
        self.metadata=deepcopy(self.metadata)
        self.indices=np.array(self.indices,dtype=int,copy=True)
        self.delta=np.broadcast_to(np.asarray(self.delta,float),(L,)).copy()
        self.down=np.broadcast_to(np.asarray(self.down,float),(L,)).copy()
        self.up=np.broadcast_to(np.asarray(self.up,float),(L,)).copy()
        if self.indices.shape!=(L,2) or len(np.unique(self.indices,axis=0))!=L or np.any(self.indices<0) or np.any(self.indices[:,0]>=512) or np.any(self.indices[:,1]<1) or np.any(self.indices[:,1]>=256): raise ValueError('Invalid independent Fourier bank')
        if np.any(_REFERENCE[tuple(self.indices.T)]): raise ValueError('Carrier bank overlaps public reference')
        if self.metadata.get('chart','global')=='bandwise':
            units=np.asarray(self.metadata.get('band_units',[]),float)
            if units.shape!=(8,) or not np.all(np.isfinite(units)) or np.any(units<=0): raise ValueError('Invalid public band units')
            if np.any(_BAND_MASK[tuple(self.indices.T)]): raise ValueError('Carrier bank overlaps band reference')
            self._band_units=units
            self._max_fft_column=int(max(self.indices[:,1].max(),_REFS[:,1].max()))
        self._band_groups=np.searchsorted(_EDGES,_radius(self.indices))
        self._index_tuple=tuple(self.indices.T)
        self._carrier_groups=tuple(np.flatnonzero(self._band_groups==g) for g in range(8))
        self.metadata.setdefault('spectral_basis','global_fft')
        self.metadata.setdefault('channel_consensus',False)
        if self.metadata['spectral_basis'] not in ('global_fft','mode_local16'): raise ValueError('Unknown spectral basis')
        if self.metadata['spectral_basis']=='mode_local16' and (self.metadata.get('chart')!='bandwise' or not np.array_equal(self.indices,_CARRIERS)): raise ValueError('Local chart requires fixed bandwise carrier bank')
        if self.metadata['channel_consensus'] and (self.metadata['spectral_basis']!='mode_local16' or self.metadata.get('objective')!='geometric_mean' or self.metadata.get('projection_geometry','conic')!='conic'): raise ValueError('Consensus requires local conic geometric mean profile')
        self.metadata.setdefault('projection_geometry', 'conic' if self.metadata.get('chart')=='bandwise' and self.metadata.get('objective','fixed')!='fixed' else 'fixed')
        if self.metadata['projection_geometry'] not in {'fixed','radial','conic'}: raise ValueError('Unknown projection geometry')
        if self.metadata['projection_geometry']!='fixed' and self.metadata.get('chart')!='bandwise': raise ValueError('Joint projection requires disjoint bandwise references')
        if 'budget_optimal' in self.metadata: raise ValueError('Legacy profile; recalibrate using a fresh output directory')
        if self.metadata.get('objective','fixed') not in {'fixed','max_min','geometric_mean','quadratic','budget_fixed','prescribed_margin'}: raise ValueError('Unknown margin objective')
        if self.metadata.get('objective','fixed')!='fixed':
            if not np.all(self.delta==self.delta[0]): raise ValueError('Budget solver requires common period')
            if not 0<float(self.metadata.get('budget_fraction',0))<=1 or not np.isfinite(float(self.metadata.get('target_psnr',np.nan))): raise ValueError('Invalid budget parameters')
        if not np.all(np.isfinite(self.delta+self.down+self.up)) or np.any(self.delta<=0) or np.any(self.down<=0) or np.any(self.up<=0) or np.any(self.down+self.up>self.delta+1e-12): raise ValueError('Invalid periods or margins')
    def as_dict(self):
        return dict(indices=self.indices.tolist(),delta=self.delta.tolist(),down=self.down.tolist(),up=self.up.tolist(),metadata=deepcopy(self.metadata))
    def save(self,path):
        p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(self.as_dict(),sort_keys=True,allow_nan=False))
    @classmethod
    def load(cls,path): return cls(**json.loads(Path(path).read_text()))

def uniform_profile(delta=22.,fraction=.25):
    """Uniform configuration of the same method, used for tests and ablations only."""
    return Profile(candidate_bank(L),delta,delta*fraction,delta*fraction,{"objective":"fixed"})

def _integer_realization_reference(host,v):
    """Exact min-SSE integer RGB increments for each nearest attainable sum.

    For a signed sum s, all optimal increments have its sign. Water filling
    distributes |s| among the three channels subject to their headroom.
    This is not a global integer optimum for Fourier magnitude constraints.
    """
    x=host.astype(np.int16); desired=np.rint(ROOT3*v).astype(np.int32)
    sign=np.where(desired<0,-1,1).astype(np.int16)
    cap=np.where(sign[...,None]>0,255-x,x).astype(np.int32)
    s=np.minimum(abs(desired),cap.sum(axis=2)); a=np.sort(cap,axis=2)
    q=np.maximum.reduce([s//3,(s-a[...,0])//2,s-a[...,0]-a[...,1]])
    q=np.maximum(q,0); d=np.minimum(cap,q[...,None]); rem=s-d.sum(axis=2)
    eligible=d<cap; d=d+(eligible & (np.cumsum(eligible,axis=2)<=rem[...,None]))
    return (x+sign[...,None]*d).astype(np.uint8),int(np.count_nonzero(abs(desired)>s))

@njit(cache=True)
def integer_realization(host,v):
 h,w,_=host.shape;out=np.empty_like(host); clipped=0
 for i in range(h):
  for j in range(w):
   desired=int(np.rint(np.sqrt(3.)*v[i,j]));sign=-1 if desired<0 else 1
   c0=255-int(host[i,j,0]) if sign>0 else int(host[i,j,0]);c1=255-int(host[i,j,1]) if sign>0 else int(host[i,j,1]);c2=255-int(host[i,j,2]) if sign>0 else int(host[i,j,2]);s=min(abs(desired),c0+c1+c2)
   if abs(desired)>s:clipped+=1
   a=min(c0,c1,c2);b=c0+c1+c2-max(c0,c1,c2)-a
   q=max(0,s//3,(s-a)//2,s-a-b)
   d0=min(q,c0);d1=min(q,c1);d2=min(q,c2);rem=s-d0-d1-d2
   if rem>0 and d0<c0:d0+=1;rem-=1
   if rem>0 and d1<c1:d1+=1;rem-=1
   if rem>0 and d2<c2:d2+=1
   out[i,j,0]=int(host[i,j,0])+sign*d0;out[i,j,1]=int(host[i,j,1])+sign*d1;out[i,j,2]=int(host[i,j,2])+sign*d2
 return out,clipped
@njit(cache=True)
def rgb_sse(host,marked):
    result=0
    for i in range(host.shape[0]):
        for j in range(host.shape[1]):
            for k in range(3):
                d=int(host[i,j,k])-int(marked[i,j,k]); result+=d*d
    return result

class InfeasibleEmbedding(ValueError):
    """Embedding could not satisfy the declared budget."""

def gate_policy():
    """Compatibility label; legacy environment values cannot restore gates."""
    return 'relaxed'

class Proposal:
    name='Proposed method'; method_id='proposal'; is_blind=True
    def __init__(self,profile): self.profile=profile
    def forward(self,x):
        if self.profile.metadata['spectral_basis']=='mode_local16':
            from .local_fourier import forward
            return forward(x)
        return rfft2(x,norm='ortho',workers=1)
    def inverse(self,z):
        if self.profile.metadata['spectral_basis']=='mode_local16':
            from .local_fourier import inverse
            return inverse(z)
        return irfft2(z,s=(512,512),norm='ortho',workers=1)
    def spectrum(self,image):
        x=np.asarray(image)
        if x.shape!=(512,512,3) or x.dtype!=np.uint8:x=normalize(x)
        return self.forward((x[...,0].astype(np.uint16)+x[...,1]+x[...,2]).astype(np.float64)/ROOT3)
    def targets(self,z,bits,a=None,budget=None):
        p=self.profile; objective=p.metadata.get('objective','fixed')
        if objective=='fixed': return project(z,bits,p.delta,p.down,p.up)
        if a is None: raise ValueError('Physical scale required for budget projection')
        d=float(p.delta[0]); b=np.asarray(bits,int)
        k=b+2*np.maximum(0,np.floor((z/d-b)/2+.5).astype(np.int64))
        t=d/2-np.abs(z-k*d)
        if budget is None: budget=energy_budget(p.metadata['target_psnr'])*p.metadata['budget_fraction']
        if objective=='geometric_mean':
            guard,feasible=optimal_log_margins(t,2*a*a,budget,d/2)
        elif objective=='quadratic':
            guard,feasible=optimal_quadratic_margins(t,2*a*a,budget,d/2)
        elif objective=='prescribed_margin':
            guard=float(p.down[0]); feasible=float(np.dot(2*a*a,np.maximum(guard-t,0)**2))<=budget+1e-7
        else:
            guard,feasible=optimal_margin(t,2*a*a,budget,d/2)
            if objective=='budget_fixed': guard=min(guard,float(p.down[0]))
        if not feasible: raise InfeasibleEmbedding('Positive-margin continuous budget infeasible')
        return project(z,b,d,guard,guard)
    def _embed(self,host,watermark):
        self.last_audit={}
        self._best_measurable=None
        try:
            result=self._embed_strict(host,watermark)
        except InfeasibleEmbedding as exc:
            retained=self._best_measurable
            result=self._embed_relaxed(host,watermark,str(exc))
            x=normalize(host); bits=(np.asarray(watermark).ravel()>0).astype(np.uint8)
            if retained is not None:
                score,candidate,audit=retained
                if score<=self._measurement_score(x,bits,result[0]):
                    result=candidate; self.last_audit=audit
                    self.last_audit.update(relaxed_fallback=True,strict_rejection_reason=str(exc),measurement_source='constrained_candidate')
        finally:
            self._best_measurable=None
        # Preserve the continuous comparison independently of the final RGB realization.
        fixed=self.last_audit.get('fixed_reference_sse')
        saved=self.last_audit.get('projection_energy_saved')
        self.last_audit.update(initial_fixed_reference_sse=fixed,
            initial_joint_reference_sse=None if fixed is None or saved is None else fixed-saved,
            initial_projection_energy_saved=saved,
            initial_projection_saving_ratio=None if fixed is None or fixed<=0 or saved is None else saved/fixed,
            initial_projection_scope='unavailable' if fixed is None or saved is None else
                ('direct_cone_candidate' if self.last_audit.get('direct_repair') else 'initial_continuous_candidate'),
            pre_consensus_rgb_sse=int(rgb_sse(normalize(host),result[0])))
        if self.profile.metadata['channel_consensus'] and self.last_audit.get('integer_certified'):
            from .consensus import refine
            x=normalize(host); marked, info=refine(self,x,watermark,result[0])
            # The final diagnostic anchor is the actual clean coordinate vector,
            # not the initial continuous target (which refinement may move).
            target=self.observe_exact(marked); field=(marked.sum(2,dtype=np.uint16).astype(float)-x.sum(2,dtype=np.uint16).astype(float))/ROOT3
            energy=float(np.sum(field*field)); hard=energy_budget(self.profile.metadata['target_psnr'])
            if rgb_sse(x,marked)>hard or not np.array_equal(parity(target,self.profile.delta),(np.asarray(watermark).ravel()>0).astype(np.uint8)):
                raise ArithmeticError('Final consensus certification failed')
            self.last_audit.update(info,integer_certified=True,realized_clean_errors=0,
                effective_continuous_budget=hard,effective_budget_fraction=1.,
                fixed_reference_sse=None,projection_energy_saved=None,
                diagnostic_target='realized_integer_spectrum')
            # Preserve initial clipping only as an explicitly named audit field.
            self.last_audit['initial_synthesis_clipped']=result[2]
            result=(marked,target,0,energy)
        if self.profile.metadata['channel_consensus'] and not self.last_audit.get('integer_certified'):
            self.last_audit['consensus_skipped_reason']='initial_embedding_uncertified'
        self.last_audit.setdefault('gate_policy',gate_policy())
        self.last_audit.setdefault('relaxed_fallback',False)
        marked=result[0]; bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        errors=int(np.count_nonzero(parity(self.observe(marked),self.profile.delta)!=bits))
        sse=rgb_sse(normalize(host),marked)
        db=self.profile.metadata.get('target_psnr')
        exact_errors=int(np.count_nonzero(parity(self.observe_exact(marked),self.profile.delta)!=bits))
        adaptive=self.profile.metadata.get('objective','fixed')!='fixed'
        self.last_audit.update(image_generated=True,clean_exact=(errors==0),
            exact_decoder_errors=exact_errors,realized_clean_errors=errors,
            integer_certified=bool(adaptive and db is not None and errors==0 and exact_errors==0 and sse<=energy_budget(db)),
            measurement_source=self.last_audit.get('measurement_source','constrained_search'),
            actual_clean_errors=errors,actual_clean_ber=errors/L,
            actual_rgb_sse=int(sse),final_rgb_sse=int(sse),rgb_budget_met=None if db is None else bool(sse<=energy_budget(db)),requested_psnr_met=None if db is None else bool(sse<=energy_budget(db)))
        return result

    def _measurement_score(self,host,bits,marked):
        p=self.profile
        errors=int(np.count_nonzero(parity(self.observe(marked),p.delta)!=bits))
        exact=int(np.count_nonzero(parity(self.observe_exact(marked),p.delta)!=bits))
        sse=rgb_sse(host,marked)
        hard=energy_budget(p.metadata['target_psnr']) if p.metadata.get('objective','fixed')!='fixed' else None
        feasible=hard is None or sse<=hard
        certified=errors==0 and exact==0 and feasible
        if p.metadata.get('measurement_target')=='matched':
            gap=abs(10*np.log10(max(sse,1e-12)/hard)) if hard else 0.
            return (not certified,gap,errors,exact,sse)
        return (not certified,errors!=0,errors,exact,not feasible,sse)

    def _retain_measurement(self,host,bits,marked,target,clipped,energy,audit):
        score=self._measurement_score(host,bits,marked)
        if self._best_measurable is None or score<self._best_measurable[0]:
            self._best_measurable=(score,(marked.copy(),target.copy(),clipped,energy),dict(audit))

    def _embed_relaxed(self,host,watermark,reason):
        """Produce a real, measurable candidate; never fabricate certification.

        Preserve the public decoder, carrier bank, and projection geometry.
        Prefer exact clean extraction, then budget feasibility and low distortion.
        No disabled repair component is re-enabled for an ablation.
        """
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        s=self.spectrum(host); ix=p._index_tuple; val=s[ix]; mag=np.abs(val); a=scales(s,p); z=mag/a
        phase=np.divide(val,mag,out=np.ones_like(val),where=mag>0)
        adaptive=p.metadata.get('objective','fixed')!='fixed'
        hard=energy_budget(p.metadata['target_psnr']) if adaptive else None
        budget=hard*float(p.metadata['budget_fraction']) if adaptive else None
        geometry=p.metadata['projection_geometry']; best=None
        # Prescribed guards remain unchanged, including point-coset ablations.
        prescribed=p.metadata.get('objective','fixed') in ('fixed','prescribed_margin')
        guards=[(p.down,p.up)] if prescribed else [(p.delta*f,p.delta*f) for f in (.25,.375,.5,.125,.0625,.015625)]
        for down,up in guards:

            target=project(z,bits,p.delta,down,up)
            if not np.array_equal(parity(target,p.delta),bits): raise ArithmeticError('Relaxed target parity mismatch')
            fixed_energy=float(np.dot(2*a*a,(target-z)**2)); energy=fixed_energy
            ds=np.zeros_like(s); ds[ix]=(a*target-mag)*phase
            effective_geometry=geometry
            if geometry!='fixed' and np.all(raw_bands(s)/p._band_units>1e-10):
                energy=0.; target=target.copy()
                for g,ri in enumerate(_BAND_REFS):
                    q=p._carrier_groups[g]; ref=s[ri]; r=np.abs(ref)
                    if not len(q): continue
                    x,y,zz,_,cost=band_projection(mag[q],r,target[q],p.delta[q],a[q[0]],p._band_units[g],geometry)
                    ds[ix[0][q],ix[1][q]]=(x-mag[q])*phase[q]
                    ds[ri]=(y-r)*np.divide(ref,r,out=np.ones_like(ref),where=r>0)
                    target[q]=zz; energy+=cost
            elif geometry!='fixed':
                effective_geometry='fixed_degenerate_reference'
            if not np.array_equal(parity(target,p.delta),bits): raise ArithmeticError('Relaxed projection parity mismatch')
            field=self.inverse(ds)
            ratio=min(1.,np.sqrt(hard/max(energy,1e-12))) if adaptive else 1.
            for scale in sorted(set([1.,ratio,.85*ratio,.65*ratio]),reverse=True):
                marked,clipped=integer_realization(host,field*scale)
                sse=rgb_sse(host,marked); errors=int(np.count_nonzero(parity(self.observe(marked),p.delta)!=bits))
                exact_errors=int(np.count_nonzero(parity(self.observe_exact(marked),p.delta)!=bits))
                feasible=hard is None or sse<=hard
                # Exact clean recovery first; prefer meeting the RGB budget among exact candidates.
                # A partially recovered payload remains explicitly uncertified.
                score=self._measurement_score(host,bits,marked)
                audit=dict(effective_continuous_budget=budget,effective_budget_fraction=p.metadata.get('budget_fraction') if adaptive else None,reserve_retries=0,initial_clean_errors=errors,realized_clean_errors=errors,exact_decoder_errors=exact_errors,correction_attempts=0,accepted_corrections=0,fixed_reference_sse=fixed_energy,projection_energy_saved=fixed_energy-energy,projection_geometry=geometry,relaxed_effective_geometry=effective_geometry,integer_certified=bool(adaptive and feasible and errors==0 and exact_errors==0),direct_repair=False,joint_feasibility=False,gate_policy='relaxed',relaxed_fallback=True,measurement_source='fallback_search',strict_rejection_reason=reason,relaxed_scale=float(scale),rgb_budget_met=bool(feasible),continuous_budget_met=bool(budget is None or energy<=budget+1e-6))
                if best is None or score<best[0]: best=(score,marked,target,clipped,energy,audit)
        _,marked,target,clipped,energy,self.last_audit=best
        # In relaxed mode only, perform bounded residual correction without the
        # hard RGB cutoff. Do not re-enable a disabled ablation component.
        initial_errors=self.last_audit['realized_clean_errors']
        if initial_errors and p.metadata.get('integer_correction',False):
            for j in range(12):

                current=self.spectrum(marked); cv=current[ix]; cm=np.abs(cv); ca=scales(current,p)
                observed=self.observe(marked); bad=parity(observed,p.delta)!=bits
                if not np.any(bad): break
                # Use the original prescribed interval when applicable; otherwise
                # use the centre to protect corrected bits against rounding.
                gdown,gup=(p.down,p.up) if prescribed else (p.delta*.5,p.delta*.5)
                ct=project(cm/ca,bits,p.delta,gdown,gup)
                cp=np.divide(cv,cm,out=np.ones_like(cv),where=cm>0)
                correction=np.zeros_like(s); correction[ix]=np.where(bad,(ca*ct-cm)*cp,0.)
                step=self.inverse(correction)
                field=(marked.sum(axis=2,dtype=np.uint16).astype(float)-host.sum(axis=2,dtype=np.uint16).astype(float))/ROOT3
                self.last_audit['correction_attempts']+=1
                candidates=[]
                for gain in (1.,1.5,2.):
                    candidate,cc=integer_realization(host,field+gain*step)
                    err=int(np.count_nonzero(parity(self.observe(candidate),p.delta)!=bits))
                    exact=int(np.count_nonzero(parity(self.observe_exact(candidate),p.delta)!=bits))
                    csse=rgb_sse(host,candidate)
                    candidates.append((err,exact,csse,candidate,cc))
                err,exact,csse,candidate,cc=min(candidates,key=lambda x:x[:3])
                if err>=self.last_audit['realized_clean_errors'] or self._measurement_score(host,bits,candidate)>=self._measurement_score(host,bits,marked): break
                marked,clipped=candidate,cc
                self.last_audit.update(realized_clean_errors=err,exact_decoder_errors=exact,
                    rgb_budget_met=bool(hard is None or csse<=hard),
                    accepted_corrections=self.last_audit['accepted_corrections']+1,
                    integer_certified=bool(adaptive and csse<=hard and err==0 and exact==0))
        self.last_audit['initial_clean_errors']=initial_errors
        return marked,target,clipped,energy

    def _embed_strict(self,host,watermark):
        p=self.profile; host=normalize(host); bits=(np.asarray(watermark).reshape(-1)>0).astype(np.uint8)
        if bits.size!=L: raise ValueError('4096 bits required')
        s=self.spectrum(host); ix=p._index_tuple; val=s[ix]; mag=np.abs(val); a=scales(s,p); z=mag/a
        objective=p.metadata.get('objective','fixed')
        adaptive=objective!='fixed'
        hard=energy_budget(p.metadata['target_psnr']) if adaptive else None
        reserve=float(p.metadata['budget_fraction']) if adaptive else 1.
        # Same deterministic retry policy for both adaptive objectives. Fixed
        # ablation remains deliberately unconstrained and is audited separately.
        fractions=([reserve]+[r for r in (.65,.60,.55,.50,.45,.40,.35,.30,.25,.20,.15,.10,.05) if r<reserve]+[r for r in (.75,.8,.85,.9,.95,1.) if r>reserve]) if adaptive else [None]
        phase=np.divide(val,mag,out=np.ones_like(val),where=mag>0)
        fixed_rejections=rgb_rejections=clean_rejections=0
        for attempt,fraction in enumerate(fractions):
            budget=hard*fraction if adaptive else None
            try: target=self.targets(z,bits,a,budget)
            except InfeasibleEmbedding:
                fixed_rejections+=1;continue
            if not np.array_equal(parity(target,p.delta),bits): raise ArithmeticError('Projected parity mismatch')
            fixed_energy=float(np.dot(2*a*a,(target-z)**2)); energy=fixed_energy
            if adaptive and energy>budget+1e-6: raise ArithmeticError('Continuous allocation exceeds budget')
            ds=np.zeros_like(s); ds[ix]=(a*target-mag)*phase
            geometry=p.metadata['projection_geometry']
            if geometry!='fixed':
                if np.any(raw_bands(s)/p._band_units<=1e-10):
                    
                    if adaptive and geometry=='conic' and p.metadata.get('direct_repair',True):
                        fixed_rejections+=1; break
                    raise InfeasibleEmbedding('Degenerate reference band')
                realized_target=target.copy(); energy=0.
                for g,ri in enumerate(_BAND_REFS):
                    q=p._carrier_groups[g]; ref=s[ri]; r=np.abs(ref)
                    # Empty carrier groups can occur in diagnostic profiles.
                    if not len(q): continue
                    x,y,zz,_,cost=band_projection(mag[q],r,target[q],p.delta[q],a[q[0]],p._band_units[g],geometry)
                    ds[ix[0][q],ix[1][q]]=(x-mag[q])*phase[q]
                    ds[ri]=(y-r)*np.divide(ref,r,out=np.ones_like(ref),where=r>0)
                    realized_target[q]=zz; energy+=cost
                target=realized_target
                if not np.array_equal(parity(target,p.delta),bits): raise ArithmeticError('Joint projection parity mismatch')
                if energy>fixed_energy+1e-5 or (adaptive and energy>budget+1e-5): raise ArithmeticError('Joint projection exceeded continuous budget')
            v=self.inverse(ds)
            marked,clipped=integer_realization(host,v)
            if not adaptive or rgb_sse(host,marked)<=hard:
                observed=self.observe_exact(marked); errors=int(np.count_nonzero(parity(observed,p.delta)!=bits))
                audit={"effective_continuous_budget":budget,"effective_budget_fraction":fraction,"reserve_retries":attempt,"initial_clean_errors":errors,"correction_attempts":0,"accepted_corrections":0,"fixed_reference_sse":fixed_energy,"projection_energy_saved":fixed_energy-energy,"projection_geometry":geometry}
                # Correct the realized spectral residual, not the decoder. Only
                # accept candidates that improve clean recovery AND obey the
                # original host-to-output hard RGB budget.
                if adaptive and errors and p.metadata.get('integer_correction',False):
                    for j in range(2):
                        audit['correction_attempts']+=1
                        bad=parity(observed,p.delta)!=bits
                        current=self.spectrum(marked); cv=current[ix]; cm=np.abs(cv)
                        ca=scales(current,p); cp=np.divide(cv,cm,out=np.ones_like(cv),where=cm>0)
                        # Push erroneous carriers toward the original feasible
                        # interior target; account for realized reference scales.
                        correction=np.zeros_like(s); correction[ix]=np.where(bad,(ca*target-cm)*cp,0.)
                        step=self.inverse(correction)
                        field=(marked.sum(axis=2,dtype=np.uint16).astype(float)-host.sum(axis=2,dtype=np.uint16).astype(float))/ROOT3
                        candidate,cc=integer_realization(host,field+step)
                        if rgb_sse(host,candidate)>hard: break
                        obs=self.observe_exact(candidate); count=int(np.count_nonzero(parity(obs,p.delta)!=bits))
                        if count>=errors: break
                        marked,observed,errors,clipped=candidate,obs,count,cc
                        audit['accepted_corrections']+=1
                        if errors==0: break
                if adaptive and ((errors and objective!='prescribed_margin') or
                        (errors==0 and not np.array_equal(parity(self.observe(marked),p.delta),bits))):
                    clean_rejections+=1
                    audit.update(realized_clean_errors=errors,integer_certified=False,direct_repair=False,joint_feasibility=False,fixed_rejections=fixed_rejections,rgb_rejections=rgb_rejections,clean_rejections=clean_rejections)
                    self._retain_measurement(host,bits,marked,target,clipped,energy,audit)
                    continue
                audit['realized_clean_errors']=errors
                audit['integer_certified']=bool(adaptive and errors==0 and rgb_sse(host,marked)<=hard)
                audit.update(direct_repair=False,joint_feasibility=False,fixed_rejections=fixed_rejections,rgb_rejections=rgb_rejections,clean_rejections=clean_rejections)
                self.last_audit=audit
                return marked,target,clipped,energy
            rgb_rejections+=1
            # An over-budget realization is still a real image. Retain it for
            # comparison with the fallback, without certifying it.
            errors=int(np.count_nonzero(parity(self.observe_exact(marked),p.delta)!=bits))
            audit=dict(effective_continuous_budget=budget,effective_budget_fraction=fraction,reserve_retries=attempt,initial_clean_errors=errors,realized_clean_errors=errors,correction_attempts=0,accepted_corrections=0,fixed_reference_sse=fixed_energy,projection_energy_saved=fixed_energy-energy,projection_geometry=geometry,integer_certified=False,direct_repair=False,joint_feasibility=False,fixed_rejections=fixed_rejections,rgb_rejections=rgb_rejections,clean_rejections=clean_rejections)
            self._retain_measurement(host,bits,marked,target,clipped,energy,audit)
        if adaptive and p.metadata['projection_geometry']=='conic' and p.metadata.get('direct_repair',True) and objective!='prescribed_margin':
            from .direct_repair import repair
            result=None
            if np.all(raw_bands(s)/p._band_units>1e-10):
                result=repair(self,host,s,bits,hard)
            if result is None and p.metadata.get('joint_feasibility',True):
                from .joint_feasibility import repair as joint_repair
                result=joint_repair(self,host,s,bits,hard)
            if result is not None:
                marked,target,clipped,energy,self.last_audit=result
                if (not np.array_equal(parity(self.observe_exact(marked),p.delta),bits) or
                    not np.array_equal(parity(self.observe(marked),p.delta),bits) or rgb_sse(host,marked)>hard):
                    self.last_audit['integer_certified']=False
                    self._retain_measurement(host,bits,marked,target,clipped,energy,self.last_audit)
                    raise InfeasibleEmbedding('Final repair candidate did not meet clean or RGB certification')
                self.last_audit.setdefault('joint_feasibility',False)
                self.last_audit.update(reserve_retries=len(fractions),fixed_rejections=fixed_rejections,rgb_rejections=rgb_rejections,clean_rejections=clean_rejections)
                return marked,target,clipped,energy
        raise InfeasibleEmbedding(f'No certified embedding: fixed_rejections={fixed_rejections}; rgb_rejections={rgb_rejections}; clean_rejections={clean_rejections}; geometry={p.metadata["projection_geometry"]}')
    def embed_details(self,host,watermark):
        marked,target,clipped,_=self._embed(host,watermark)
        return marked,target,self.observe(marked)-target,clipped
    def embed(self,host,watermark): return self._embed(host,watermark)[0],None
    def observe_exact(self,marked):
        s=self.spectrum(marked); return np.abs(s[self.profile._index_tuple])/scales(s,self.profile)
    def observe(self,marked):
        # Common factor cancels for nondegenerate public scales. Near parity
        # boundaries, use the original double-precision path.
        p=self.profile; x=np.asarray(marked)
        if x.shape!=(512,512,3) or x.dtype!=np.uint8:x=normalize(x)
        if p.metadata['spectral_basis']=='mode_local16':
            f=self.forward(_rgb_sum_float32(x))
        elif p.metadata.get('chart','global')=='bandwise':
            # DFT separability: all observed bins are in retained columns.
            # Keep the original double-precision certification/fallback path.
            v=rfft(_rgb_sum_float32(x),axis=1,norm='ortho',workers=1)
            f=fft(np.ascontiguousarray(v[:,:p._max_fft_column+1]),axis=0,norm='ortho',workers=1)
        else:
            f=rfft2((x[...,0].astype(np.uint16)+x[...,1]+x[...,2]).astype(np.float32),norm='ortho',workers=1)
        if p.metadata.get('chart','global')=='bandwise':
            if np.any(raw_bands(f)/p._band_units<=2e-10):return self.observe_exact(x)
        elif not np.any(abs(f[_REFERENCE])>0):return self.observe_exact(x)
        z=abs(f[p._index_tuple])/scales(f,p);q=z/p.delta
        if np.any(abs(q-np.floor(q)-.5)<(2e-6+2e-7*abs(q))):return self.observe_exact(x)
        return z
    def decode_coordinates(self,z): return (parity(z,self.profile.delta).reshape(64,64)*255).astype(np.uint8)
    def extract(self,marked,key=None,*,host_rgb=None): return self.decode_coordinates(self.observe(marked))
    def diagnostic_coordinates(self,z,target,syn):
        p=self.profile; total=z-target; centres=np.floor(target/p.delta+.5)*p.delta
        left=target-centres+p.delta/2; right=centres+p.delta/2-target
        bound=float(np.mean((total<=-left)|(total>=right)))
        # Actual per-embedding minimum margin, not the placeholder profile guard.
        guard=float(np.min(np.minimum(left,right)))
        conservative=float(np.mean(abs(total)>=guard))
        margins=np.minimum(left,right); cap=p.delta/2
        vulnerability=integrated_vulnerability(margins/cap,1.)
        # Union bound at a fixed normalized radius 1/2; actual perturbation
        # includes integer synthesis and reference-scale changes.
        log_bound=min(1.,float(np.mean(abs(total)/cap>=.5))+vulnerability/np.log(2.))
        return dict(ber_bound=bound,uniform_ber_bound=conservative,log_ber_bound=log_bound,integrated_vulnerability=vulnerability,geometric_mean_margin=float(np.exp(np.mean(np.log(margins)))),target_min_margin=guard,realized_min_margin=float(np.min(np.maximum(0,np.minimum(left+syn,right-syn)))),synthesis_abs_mean=float(np.mean(abs(syn))),journey_abs_mean=float(np.mean(abs(total-syn))),guard_violation=conservative)
    def diagnostic(self,observed,target,syn,bits): return self.diagnostic_coordinates(self.observe(observed),target,syn)
    def extract_diagnostic(self,observed,target,syn):
        z=self.observe(observed); return self.decode_coordinates(z),self.diagnostic_coordinates(z,target,syn)

def balanced(seed):
    b=np.repeat(np.arange(2,dtype=np.uint8),2048); np.random.default_rng(seed).shuffle(b); return b.reshape(64,64)*255

def _calibration_conditions(workflow_ids=None):
    ids={'N02','N14','N26'}
    normal=[c for c in normal60() if c.id in ids]
    workflows=[w for w in operational24() if w.id in (workflow_ids or ['R02','R08','R17'])]
    if not workflows: raise ValueError('No calibration workflows')
    return normal,workflows

def _calibration_pair(task,engine=None):
    """One independent development pair; return only completed observations."""
    j,pdict,x,wm,seed,normal,workflows=task

    if engine is None:
        from .workflows import Engine
        with Engine() as owned:
            return _calibration_pair(task,owned)
    from watermark_pipeline.shared.metrics import nc,ssim
    m=Proposal(Profile(**pdict))
    try: y,t,clip,e=m._embed(x,wm)
    except InfeasibleEmbedding:

        return j,1,None

    # Quality is ranked separately; this pair produced measurements.
    failed=0
    sse=float(np.sum((x.astype(float)-y)**2)); clean=float(np.mean(m.extract(y)!=wm))
    npred=[m.extract(apply_normal(y,c,seed+j)) for c in normal]
    opred=[m.extract(engine.apply(y,c)[0]) for c in workflows]
    n=float(np.mean([np.mean(v!=wm) for v in npred])); o=float(np.mean([np.mean(v!=wm) for v in opred]))
    row=(sse,clean,n,o,clip,e,m.last_audit['effective_continuous_budget'],np.mean([nc(wm,v) for v in npred]),np.mean([nc(wm,v) for v in opred]),ssim(x,y))

    return j,failed,[float(v) for v in row]

def calibrate(hosts,engine,seed=42,delta_values=(14.,16.,18.,20.),workflow_ids=None,variant="global",watermarks=None,checkpoint_dir=None,pool=None):
    """Freeze band units on development fit hosts; select period on disjoint
    development validation hosts. No test image participates in calibration.
    The continuous reserve is the tested pilot value, not an RGB theorem.
    """
    if len(hosts)<2: raise ValueError('At least two development hosts required')
    hosts=[normalize(x) for x in hosts]; order=np.random.default_rng(seed).permutation(len(hosts)); nv=max(1,len(hosts)//5)
    fit=[hosts[i] for i in order[nv:]]; val=[hosts[i] for i in order[:nv]]
    units=fit_units(fit); normal,workflows=_calibration_conditions(workflow_ids)
    if variant not in ('global','consensus'): raise ValueError('Unknown proposal variant')
    local=variant=='consensus'
    if local:
        from .local_fourier import MODE_UNIT_RATIOS
        units=(np.asarray(units)*MODE_UNIT_RATIOS).tolist()
    if watermarks is None:
        from .data import payloads
        watermarks=[w for _,w in payloads(Path(__file__).resolve().parents[2])]
    if len(watermarks)!=2: raise ValueError("Exactly two manuscript watermarks required")
    if checkpoint_dir is not None:
        import hashlib
        from .runner import stable, code_hash, environment
        digest=lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        checkpoint_dir=Path(checkpoint_dir)/stable([code_hash(),environment(),seed,variant,list(delta_values),[c.id for c in normal+workflows],[digest(x) for x in hosts],[digest(w) for w in watermarks]])
    summaries=[]
    def make(d,db,chart='bandwise',objective='geometric_mean'):
        return Profile(_CARRIERS,d,d/4,d/4,dict(chart=chart,band_units=units,objective=objective,budget_fraction=.7,target_psnr=db,coordinate_chart='bandwise_safe_set',spectral_basis='mode_local16' if local else 'global_fft',projection_geometry='conic' if chart=='bandwise' else 'fixed',integer_correction=True,direct_repair=True,joint_feasibility=True))
    def evaluate(p):
        from .runner import stable, profile_identity
        from .fast_runtime import atomic_json
        budget=energy_budget(p.metadata['target_psnr'])
        pairs=[(x,w) for x in val for w in watermarks]
        key=stable(profile_identity(p))
        cached={}
        folder=Path(checkpoint_dir)/key if checkpoint_dir is not None else None
        if folder is not None:
            folder.mkdir(parents=True,exist_ok=True)
            for j in range(len(pairs)):
                f=folder/f'{j}.json'
                if f.exists(): cached[j]=json.loads(f.read_text())
        tasks=[(j,p.as_dict(),x,w,seed,normal,workflows) for j,(x,w) in enumerate(pairs) if j not in cached]
        def save(result):
            j,failed,row=result
            cached[j]={'failed':failed,'row':row}
            if folder is not None: atomic_json(folder/f'{j}.json',cached[j])
        if pool is None:
            for task in tasks:
                save(_calibration_pair(task,engine))
        elif tasks:
            it=pool.imap_unordered(_calibration_pair,tasks,chunksize=1)
            for result in it:
                save(result)
        records=[cached[j]['row'] for j in range(len(pairs)) if cached[j]['row'] is not None]
        failures=sum(cached[j]['failed'] for j in range(len(pairs)))
        print(f"Proposal calibration: target={p.metadata['target_psnr']} period={p.delta[0]} profile={key[:10]} pairs={len(pairs)} reused={len(pairs)-len(tasks)} failures={failures}",flush=True)
        a=np.asarray(records,float).reshape(-1,10); n=len(val)*len(watermarks)
        ps=10*np.log10(255**2*val[0].size/np.maximum(a[:,0],1e-12))
        def mean(v): return float(np.mean(v)) if len(v) else None
        # Distortion and measured BER are conditional on successful embedding;
        # infeasibility is separately reported and ranks before robustness.
        return dict(psnr=mean(ps),min_psnr=float(ps.min()) if len(ps) else None,
            mean_integer_sse=mean(a[:,0]),clean_ber=mean(a[:,1]),
            exact_clean_fraction=float(np.sum(a[:,1]==0)/n),normal_ber=mean(a[:,2]),
            operational_ber=mean(a[:,3]),balanced_ber=mean(a[:,2:4]),normal_nc=mean(a[:,7]),operational_nc=mean(a[:,8]),ssim=mean(a[:,9]),
            clipping_mean=mean(a[:,4]),embedding_failures=failures,attempted_embeddings=n,
            distortion_feasible_fraction=float(np.sum(a[:,0]<=budget)/n),
            continuous_feasible_fraction=None if p.metadata['objective']=='fixed' else float(np.sum(a[:,5]<=a[:,6]+1e-6)/n))
    def select(db,periods=None,consensus=False):
        candidates=[]
        for d in (delta_values if periods is None else periods):
            p=make(d,db); p.metadata['channel_consensus']=consensus; p.metadata['measurement_target']='matched' if db!=45.0 else 'main'; v=evaluate(p); p.metadata['validation']=v
            summaries.append(dict(target_psnr=db,period=float(d),channel_consensus=consensus,validation=v))
            score=(v['embedding_failures'],1-v['distortion_feasible_fraction'],1-v['continuous_feasible_fraction'],1-v['exact_clean_fraction'],v['clean_ber'] if v['clean_ber'] is not None else 1.,v['balanced_ber'] if v['balanced_ber'] is not None else 1.,-v['psnr'] if v['psnr'] is not None else float('inf'))
            candidates.append((score,p))
        return min(candidates,key=lambda x:x[0])[1]
    main_floor=45.0
    main=select(main_floor,consensus=local); matched={f"matched_{db}":select(db).as_dict() for db in (46,48,50,52)}
    d=float(main.delta[0]); variants={}
    # Same fixed carrier assignment, margins, budget and decoder in both ablations.
    for geometry in ('fixed','radial'):
        p=make(d,main_floor); p.metadata['projection_geometry']=geometry
        p.metadata['validation']=evaluate(p); variants[geometry+'_reference']=p.as_dict()
    q=make(d,main_floor); q.metadata['direct_repair']=False; q.metadata['integer_correction']=False; q.metadata['joint_feasibility']=False; q.metadata['validation']=evaluate(q); variants['integer_repair_disabled']=q.as_dict()
    q=make(d,main_floor); q.metadata['joint_feasibility']=False; q.metadata['validation']=evaluate(q); variants['free_frequency_disabled']=q.as_dict()
    # Direct controls: same transform and public carrier bank, same hard budget.
    control_search=[]
    for name,fraction in [('point_coset',.5),('guarded_qim',.25)]:
        candidates=[]
        # Lower periods can be necessary for fixed guards to meet the budget.
        for dd in sorted(set([*delta_values,4.,6.,8.,10.,12.])):
            q=make(dd,main_floor,objective='prescribed_margin'); q.down[:]=dd*fraction; q.up[:]=dd*fraction; q.metadata['projection_geometry']='fixed'
            v=evaluate(q); q.metadata['validation']=v
            control_search.append({'control':name,'period':float(dd),'validation':v})
            score=(v['embedding_failures'],1-v['distortion_feasible_fraction'],1-v['exact_clean_fraction'],v['balanced_ber'] if v['balanced_ber'] is not None else 1.)
            candidates.append((score,q))
        variants[name]=min(candidates,key=lambda v:v[0])[1].as_dict()
    # Reuse identical development candidates, but select using single attacks only.
    candidate_rows=[r for r in summaries if r['target_psnr']==main_floor]
    def normal_score(r):
        v=r['validation']; return (v['embedding_failures'],1-v['distortion_feasible_fraction'],1-v['continuous_feasible_fraction'],1-v['exact_clean_fraction'],v['clean_ber'] if v['clean_ber'] is not None else 1.,v['normal_ber'] if v['normal_ber'] is not None else 1.,-v['psnr'] if v['psnr'] is not None else float('inf'))
    best_normal=min(candidate_rows,key=normal_score); q=make(best_normal['period'],main_floor); q.metadata['validation']=best_normal['validation']; q.metadata['selection_objective']='single_attacks_only'
    variants['single_attack_calibration']=q.as_dict()
    if local:
        # Main period selected using final consensus on development pairs only.
        base=make(d,main_floor); base.metadata['validation']=evaluate(base)
        variants['consensus_disabled']=base.as_dict()
        variants.pop('single_attack_calibration',None)  # local controls use the same frozen period
        for name in matched:
            q=Profile(**matched[name]); q.metadata['pre_consensus_validation']=q.metadata.pop('validation'); q.metadata['channel_consensus']=True
            q.metadata['validation']=evaluate(q); matched[name]=q.as_dict()
        main.metadata['pre_consensus_validation']=base.metadata['validation']
        # Compare the two channel banks exclusively on development pairs.
        # Promote only a strict four-metric improvement; no selection on tests.
        alt=Profile(**deepcopy(main.as_dict())); alt.metadata['consensus_channels']='ordered'
        av=evaluate(alt); bv=main.metadata['validation']
        def dominates(a,b):
            return (a['embedding_failures']==0 and a['exact_clean_fraction']==1 and a['distortion_feasible_fraction']==1
                and all(a[k] is not None and b[k] is not None for k in ('normal_ber','operational_ber','normal_nc','operational_nc'))
                and all(a[k]<b[k] for k in ('normal_ber','operational_ber'))
                and all(a[k]>b[k] for k in ('normal_nc','operational_nc'))
                and all(a[k] is not None and b[k] is not None and a[k]>=b[k] for k in ('psnr','ssim')))
        selected=dominates(av,bv)
        main.metadata['channel_bank_validation']={'individual':bv,'ordered':av,'selected':'ordered' if selected else 'individual','scope':'development pairs only; strict improvement in both BER and both NC without mean PSNR/SSIM loss'}
        if selected:
            main.metadata['consensus_channels']='ordered'; main.metadata['validation']=av
            # Ensure all matched-distortion points use the same selected primary method.
            for name in matched:
                q=Profile(**matched[name]); q.metadata['consensus_channels']='ordered'; q.metadata['validation']=evaluate(q); matched[name]=q.as_dict()
        main.metadata['period_selection']='development_consensus_feasibility_then_balanced_ber'; main.metadata['matched_period_selection']='local_base_development_search_then_consensus_validation'
        main.metadata['mode_unit_ratios']=list(MODE_UNIT_RATIOS)
    main.metadata.update(**matched,ablation_profiles=variants,control_calibration_candidates=control_search,calibration_candidates=summaries,calibration_conditions=[c.id for c in normal+workflows],dev_fit_indices=order[nv:].tolist(),dev_validation_indices=order[:nv].tolist(),development_hosts=len(hosts),fit_hosts=len(fit),validation_hosts=len(val),parameter_grid=list(delta_values),energy_scope='Fast conditional conic projection plus direct-cone and free-frequency integer-budget repair; certified RGB feasibility; no global integer optimality claim')
    return main
