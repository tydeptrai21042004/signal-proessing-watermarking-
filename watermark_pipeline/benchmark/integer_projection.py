"""Separable integer proximal rounding; feasible primal, not global Fourier optimum."""
import numpy as np
from numba import njit
@njit(cache=True)
def allocation(s,c0,c1,c2):
    a=min(c0,c1,c2); b=c0+c1+c2-max(c0,c1,c2)-a
    q=max(0,s//3,(s-a)//2,s-a-b)
    d0=min(q,c0);d1=min(q,c1);d2=min(q,c2);rem=s-d0-d1-d2
    if rem>0 and d0<c0:d0+=1;rem-=1
    if rem>0 and d1<c1:d1+=1;rem-=1
    if rem>0 and d2<c2:d2+=1;rem-=1
    return d0,d1,d2
@njit(cache=True)
def cost(s,c0,c1,c2):
    a,b,c=allocation(s,c0,c1,c2);return a*a+b*b+c*c
@njit(cache=True)
def proximal(host,field,price):
    h,w,_=host.shape;out=np.empty_like(host);sse=0;clipped=0
    for i in range(h):
        for j in range(w):
            u=np.sqrt(3.)*field[i,j];sign=1 if u>=0 else -1;u=abs(u)
            c0=255-int(host[i,j,0]) if sign>0 else int(host[i,j,0]);c1=255-int(host[i,j,1]) if sign>0 else int(host[i,j,1]);c2=255-int(host[i,j,2]) if sign>0 else int(host[i,j,2]);maxs=c0+c1+c2
            if u>maxs+.5:clipped+=1
            low=0;high=min(maxs,int(np.ceil(u)))
            while low<high:
                s=(low+high+1)//2
                marginal=2*s-1-2*u+price*(cost(s,c0,c1,c2)-cost(s-1,c0,c1,c2))
                if marginal<=0:low=s
                else:high=s-1
            d0,d1,d2=allocation(low,c0,c1,c2);sse+=d0*d0+d1*d1+d2*d2
            out[i,j,0]=int(host[i,j,0])+sign*d0;out[i,j,1]=int(host[i,j,1])+sign*d1;out[i,j,2]=int(host[i,j,2])+sign*d2
    return out,sse,clipped
@njit(cache=True)
def budget_realization(host,field,budget):
    out,e,c=proximal(host,field,0.)
    if e<=budget:return out,e,c
    lo=0.;hi=1.
    while True:
        best,e,c=proximal(host,field,hi)
        if e<=budget:break
        hi*=2.
    for _ in range(10):
        mid=(lo+hi)*.5;y,ey,cy=proximal(host,field,mid)
        if ey<=budget:hi=mid;best=y;e=ey;c=cy
        else:lo=mid
    return best,e,c
