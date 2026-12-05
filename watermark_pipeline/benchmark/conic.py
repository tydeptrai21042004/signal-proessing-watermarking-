"""Continuous Euclidean projection of one spectral band onto a safe cone.

All carrier and reference indices are disjoint, non-self-conjugate FFT bins.
The normalized interval endpoints are fixed by the upstream margin allocator.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def _shift(sr, pre, total):
    n=len(sr)
    for k in range(n):
        tau=(total-pre[n]+pre[k])/(n-k)
        if sr[k]+tau>=0:
            return tau
    return -sr[-1]

@njit(cache=True)
def cone_bisection(m,r,lo,hi,unit):
    """Positive reference chart; solve monotone scalar derivative by bisection."""
    n=len(r); c=n*unit; a0=np.sum(r)/c
    sr=np.sort(r); pre=np.zeros(n+1)
    for i in range(n): pre[i+1]=pre[i]+sr[i]
    e0=np.sum((np.minimum(np.maximum(m,a0*lo),a0*hi)-m)**2)
    # Cauchy-Schwarz gives a bracket from the fixed-reference feasible cost.
    gap=np.sqrt(e0*n)/c
    low=max(1e-10,a0-gap); high=max(low,a0+gap+1e-12)
    for _ in range(40):
        a=(low+high)*.5; tau=_shift(sr,pre,c*a); derivative=c*tau
        for i in range(len(m)):
            if m[i]<a*lo[i]: derivative+=lo[i]*(a*lo[i]-m[i])
            elif m[i]>a*hi[i]: derivative+=hi[i]*(a*hi[i]-m[i])
        if derivative>0: high=a
        else: low=a
    a=(low+high)*.5; tau=_shift(sr,pre,c*a)
    return np.minimum(np.maximum(m,a*lo),a*hi),np.maximum(r+tau,0),a


@njit(cache=True)
def cone(m,r,lo,hi,unit):
 n=len(r); C=n*unit; a0=np.sum(r)/C; sr=np.sort(r); pre=np.zeros(n+1)
 for i in range(n):pre[i+1]=pre[i]+sr[i]
 e0=np.sum((np.minimum(np.maximum(m,a0*lo),a0*hi)-m)**2); gap=np.sqrt(e0*n)/C
 low=max(1e-10,a0-gap); high=max(low,a0+gap+1e-12); a=min(high,max(low,a0))
 for _ in range(40):
  tau=_shift(sr,pre,C*a); k=0
  for j in range(n):
   if sr[j]+tau>0:k+=1
  d=C*tau; slope=C*C/max(1,k)
  for j in range(len(m)):
   if m[j]<a*lo[j]:d+=lo[j]*(a*lo[j]-m[j]);slope+=lo[j]*lo[j]
   elif m[j]>a*hi[j]:d+=hi[j]*(a*hi[j]-m[j]);slope+=hi[j]*hi[j]
  if abs(d/slope)<=1e-13*max(1.,abs(a)):break
  if d>0:high=a
  else:low=a
  nxt=a-d/slope
  a=nxt if low<nxt<high else .5*(low+high)
 tau=_shift(sr,pre,C*a)
 return np.minimum(np.maximum(m,a*lo),a*hi),np.maximum(r+tau,0),a

def band_projection(m,r,target,delta,a,unit,mode):
    """Fixed, radial, or conic projection; return physical and normalized targets."""
    t=a*target
    if mode=='radial':
        R=np.dot(r,r); rho=(R+np.dot(t,m))/(R+np.dot(t,t))
        x,y,scale=rho*t,rho*r,rho*a
    elif mode=='conic':
        k=np.floor(target/delta+.5)
        guard=np.maximum(1e-8,delta/2-np.abs(target-k*delta))
        lo=np.maximum(0,k*delta-delta/2+guard); hi=k*delta+delta/2-guard
        x,y,scale=cone(m,r,lo,hi,unit)
    elif mode=='fixed':
        x,y,scale=t,r,a
    else: raise ValueError('Unknown projection geometry')
    if scale<1e-10 or not np.isfinite(scale): raise ValueError('Degenerate projective reference')
    before=2*np.sum((t-m)**2); after=2*(np.sum((x-m)**2)+np.sum((y-r)**2))
    if after>before+1e-5: raise ArithmeticError('Reference projection increased continuous cost')
    if abs(np.mean(y)/unit-scale)>1e-9*max(1,scale): raise ArithmeticError('Reference equality failed')
    return x,y,x/scale,float(before),float(after)
