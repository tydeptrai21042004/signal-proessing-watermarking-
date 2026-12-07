"""Direct safe-cone candidates and budgeted integer feedback; bounded heuristic."""
import numpy as np
from scipy.fft import irfft2
from .conic import cone
from .integer_projection import budget_realization
from .fast_runtime import deadline_reached

def direct_candidate(s,p,bits,f,rho=1.):
    from .proposal import scales,project,_BAND_REFS,parity
    ix=p._index_tuple;v=s[ix];m=abs(v);a=scales(s,p);z=m/a;g=p.delta*f
    target=project(z/rho,bits,p.delta,g,g);k=np.floor(target/p.delta+.5);lo=np.maximum(0,k*p.delta-p.delta/2+g);hi=k*p.delta+p.delta/2-g
    ds=np.zeros_like(s);normalized=target.copy();energy=0.;fixed=0.
    for j,ri in enumerate(_BAND_REFS):
        q=p._carrier_groups[j]
        if not len(q):continue
        ref=s[ri];r=abs(ref);x,y,scale=cone(m[q],r,lo[q],hi[q],p._band_units[j]);normalized[q]=x/scale
        ds[ix[0][q],ix[1][q]]=(x-m[q])*np.divide(v[q],m[q],out=np.ones_like(v[q]),where=m[q]>0)
        ds[ri]=(y-r)*np.divide(ref,r,out=np.ones_like(ref),where=r>0)
        energy+=2*(np.sum((x-m[q])**2)+np.sum((y-r)**2));fixed+=2*np.sum((np.clip(m[q],a[q]*lo[q],a[q]*hi[q])-m[q])**2)
    if not np.array_equal(parity(normalized,p.delta),bits):raise ArithmeticError('Direct cone parity mismatch')
    return ds,normalized,float(energy),float(fixed)

def repair(model,host,s,bits,hard,max_steps=5):
    from .proposal import spectrum,scales,parity,ROOT3,rgb_sse,integer_realization
    p=model.profile;ix=p._index_tuple;xsum=host.sum(axis=2,dtype=np.uint16).astype(float)
    for f in (.25,.15,.08):
        if deadline_reached(): return None
        candidates=[]
        for rho in (1.,.90,1.10):
            ds,t,e,fe=direct_candidate(s,p,bits,f,rho)
            if e<=hard+1e-6:candidates.append((rho,ds,t,e,fe))
        for rho,ds,t,e,fe in sorted(candidates,key=lambda q:q[3]):
            v=irfft2(ds,s=(512,512),norm='ortho',workers=1);y,clip=integer_realization(host,v);actual=rgb_sse(host,y)
            if actual>hard:y,actual,clip=budget_realization(host,v,hard)
            centre=np.floor(t/p.delta+.5)*p.delta;prev=4097;initial=None
            for it in range(max_steps+1):
                if deadline_reached(): return None
                ss=spectrum(y);cv=ss[ix];cm=abs(cv);a=scales(ss,p);z=cm/a;err=int(np.count_nonzero(parity(z,p.delta)!=bits))
                if initial is None:initial=err
                if err==0 and actual<=hard and np.array_equal(parity(model.observe(y),p.delta),bits):
                    return y,t,clip,e,dict(effective_continuous_budget=hard,effective_budget_fraction=1.,reserve_retries=0,initial_clean_errors=initial,correction_attempts=it,accepted_corrections=it,fixed_reference_sse=fe,projection_energy_saved=fe-e,projection_geometry='conic',realized_clean_errors=0,integer_certified=True,direct_repair=True,repair_guard_fraction=f,repair_scale_seed=rho)
                if it==max_steps:break
                lo=np.maximum(0,centre-p.delta/2+p.delta*f);hi=centre+p.delta/2-p.delta*f;desired=np.clip(z,lo,hi);step=np.zeros_like(s);step[ix]=(a*desired-cm)*np.divide(cv,cm,out=np.ones_like(cv),where=cm>0)
                spatial=irfft2(step,s=(512,512),norm='ortho',workers=1);field=(y.sum(axis=2,dtype=np.uint16).astype(float)-xsum)/ROOT3;v=field+spatial*(1.6 if err>=prev else 1.1)
                y,clip=integer_realization(host,v);actual=rgb_sse(host,y)
                if actual>hard:y,actual,clip=budget_realization(host,v,hard)
                prev=err
    return None
