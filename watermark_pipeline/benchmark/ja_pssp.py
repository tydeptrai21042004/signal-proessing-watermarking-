"""Secret-phase safe-set projection: continuous minimum energy, bounded canonical search.
Continuous minimum-energy projection followed by three integer realization passes.
No original host, payload, attack parameters or trace are used in extraction.
"""
import numpy as np
import cv2
from scipy.fft import dctn, idctn
from .attacks import normalize

PERIODS = (25.224,)*4
LUMA = np.array([.299,.587,.114],np.float32)

class JourneyProjection:
    def __init__(self,n=16,delta=None,h=.1,registration=True,attenuation=True):
        if delta is None: delta=(24.,)*((n//8)**2)
        self.registration=registration;self.attenuation=attenuation;self.n=n;self.d=np.asarray(delta,dtype=np.float64);self.h=h;self.k=(n//8)**2;self.t=512//n
        self.ix=np.array(sorted([(i,j) for i in range(n) for j in range(n) if i+j],key=lambda a:(sum(x*x for x in a),a))[:self.k]).T
        self.u=np.random.default_rng(1232).uniform(-.5,.5,(self.t,self.t,self.k))
        self.interp=cv2.INTER_LANCZOS4
    def analysis(self,x):
        y=np.einsum('ijk,k->ij',x.astype(np.float32),np.array([.299,.587,.114],np.float32))*np.sqrt(3)
        return dctn(y.reshape(self.t,self.n,self.t,self.n).transpose(0,2,1,3),axes=(-2,-1),norm='ortho')
    def coords(self,x):return self.analysis(x)[:,:,self.ix[0],self.ix[1]]
    def embed(self,x,b):
        # Minimum RGB Euclidean norm subject to the required luminance displacement.
        y=x.copy();b=b.reshape(self.u.shape);a=self.coords(x)/self.d-self.u;k=b+2*np.rint((a-b)/2);target=self.d*(self.u+k+np.clip(a-k,-self.h,self.h))
        w=np.array([.299,.587,.114],np.float32);w=w/(w@w)
        for i in range(3):
            z=self.coords(y);e=np.zeros((self.t,self.t,self.n,self.n),np.float32);e[:,:,self.ix[0],self.ix[1]]=target-z
            dy=idctn(e,axes=(-2,-1),norm='ortho').transpose(0,2,1,3).reshape(512,512)/np.sqrt(3)
            y=np.clip(np.rint(y.astype(float)+dy[:,:,None]*w),0,255).astype(np.uint8)
        self.target=target
        return y
    def decode(self,received):
        from .canonical_receiver import decode
        return decode(self,received)
