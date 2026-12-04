"""Exact continuous margin allocation; max-min retained only for ablation."""
import numpy as np
from numba import njit
import math

def energy_budget(db):
    return 3*512**2*255**2*10**(-float(db)/10)

def optimal_margin(t,w,budget,cap):
    """Largest positive guard under sum w*(gamma-t)_+^2 <= budget.

    Returns (margin, feasible). If the minimum positive guard is infeasible,
    returns that guard with False; caller must audit the violation. The tiny
    guard is a numerical boundary convention, not a hard-RGB guarantee.
    """
    t=np.asarray(t,float); w=np.asarray(w,float); floor=min(1e-8,cap)
    if t.ndim!=1 or w.shape!=t.shape or np.any(w<=0) or not np.isfinite(t+w).all() or not np.isfinite(budget) or budget<0 or not np.isfinite(cap) or cap<=0: raise ValueError('Invalid frontier inputs')
    def en(g): return float(np.dot(w,np.maximum(g-t,0)**2))
    if en(floor)>budget: return floor,False
    if en(cap)<=budget: return float(cap),True
    j=np.argsort(t); ts=t[j]; ws=w[j]; W=np.cumsum(ws); S=np.cumsum(ws*ts); Q=np.cumsum(ws*ts*ts)
    # Evaluate each active interval at its upper endpoint (including cap).
    upper=np.minimum(np.r_[ts[1:],cap],cap)
    cost=W*upper**2-2*S*upper+Q
    valid=(upper>=floor)&(ts<cap)&(cost>=budget)
    ii=np.flatnonzero(valid)
    i=int(ii[0]) if len(ii) else int(np.searchsorted(ts,cap,side='left')-1)
    g=(S[i]+np.sqrt(max(0.,S[i]**2+W[i]*(budget-Q[i]))))/W[i]
    g=float(np.clip(g,max(floor,ts[i]),upper[i]))
    return g,True


def optimal_log_margins(t,w,budget,cap,floor=1e-8):
    """Unique geometric-mean optimum, using monotone dual bisection.

    Return (margins, feasible). The floor is a numerical guard, not an
    attack-specific parameter. Infeasible requests return the minimum-cost
    margin vector and False; the embedder must not accept that result.
    """
    t=np.asarray(t,dtype=float); w=np.asarray(w,dtype=float)
    if (t.ndim!=1 or not t.size or w.shape!=t.shape or
        not np.isfinite(t).all() or not np.isfinite(w).all() or np.any(w<=0) or
        not np.isfinite(budget) or budget<0 or not np.isfinite(cap) or
        not np.isfinite(floor) or not 0<floor<=cap or np.any(t>cap)):
        raise ValueError('Invalid geometric-mean frontier inputs')
    lower=np.maximum(t,floor)
    def cost(m): return float(np.dot(w,(m-t)**2))
    if cost(lower)>budget: return lower,False
    upper=np.full_like(t,cap)
    if cost(upper)<=budget: return upper,True
    if cost(lower)==budget: return lower,True
    return _log_dual(t,w,float(budget),float(cap),lower),True

@njit(cache=True)
def _log_dual(t,w,budget,cap,lower):
    # Feasible-side bisection; no per-iteration array allocations.
    best=lower.copy(); trial=np.empty_like(t)
    lo=0.; hi=0.
    for i in range(t.size):
        hi=max(hi,w[i]*cap*(cap-t[i]))
    for _ in range(60):
        mid=lo+(hi-lo)*.5
        if mid==lo or mid==hi: break
        energy=0.
        for i in range(t.size):
            q=mid/w[i]; square=t[i]*t[i]+4*q
            disc=math.sqrt(square) if math.isfinite(square) else math.hypot(t[i],2*math.sqrt(q))
            root=2*q/(disc-t[i]) if t[i]<0 else (t[i]+disc)*.5
            m=min(cap,max(lower[i],root)); trial[i]=m
            energy+=w[i]*(m-t[i])**2
        if energy<=budget:
            lo=mid; best[:]=trial
        else: hi=mid
    return best

@njit(cache=True)
def _quadratic_dual(t,w,budget,cap,lower):
    best=lower.copy(); trial=np.empty_like(t)
    if np.sum(w*(cap-t)**2)<=budget: return np.full_like(t,cap)
    lo=0.; hi=1.
    while True:
        e=0.
        for i in range(t.size):
            m=max(lower[i],(cap+hi*w[i]*t[i])/(1+hi*w[i])); e+=w[i]*(m-t[i])**2
        if e<=budget or hi>1e30: break
        hi*=2
    for _ in range(60):
        mid=(lo+hi)*.5; e=0.
        for i in range(t.size):
            m=max(lower[i],(cap+mid*w[i]*t[i])/(1+mid*w[i])); trial[i]=m; e+=w[i]*(m-t[i])**2
        if e<=budget: hi=mid; best[:]=trial
        else: lo=mid
    return best

def optimal_quadratic_margins(t,w,budget,cap):
    t=np.asarray(t,float); w=np.asarray(w,float); lower=np.maximum(t,1e-8)
    if np.dot(w,(lower-t)**2)>budget: return lower,False
    return _quadratic_dual(t,w,budget,cap,lower),True


def integrated_vulnerability(margins,cap):
    """Integral of the margin CDF against dr/r, for positive margins <= cap."""
    m=np.asarray(margins,float)
    if not m.size or not np.isfinite(m).all() or np.any(m<=0) or np.any(m>cap+1e-10):
        raise ValueError('Invalid decoding margins')
    return float(np.mean(np.log(cap/np.minimum(m,cap))))
