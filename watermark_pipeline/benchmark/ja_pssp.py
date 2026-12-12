"""JA-PSSP: frozen native_risk32 prototype from the operational evidence archive.
Continuous minimum-energy projection followed by three integer realization passes.
No original host, payload, attack parameters or trace are used in extraction.
"""
import numpy as np
import cv2
from scipy.fft import dctn, idctn
from .attacks import normalize

PERIODS = (23.5,25.,25.,25.,25.,25.,24.5,23.5,24.5,24.,24.,23.,24.,23.,23.,21.5)
LUMA = np.array([.299,.587,.114],np.float32)

class JourneyProjection:
    def __init__(self,n=32,delta=PERIODS,h=.1,registration=True,attenuation=True):
        self.registration=registration;self.attenuation=attenuation;self.n=n;self.d=np.asarray(delta,dtype=np.float64);self.h=h;self.k=(n//8)**2;self.t=512//n
        self.ix=np.array(sorted([(i,j) for i in range(n) for j in range(n) if i+j],key=lambda a:(sum(x*x for x in a),a))[:self.k]).T
        self.u=np.random.default_rng(1232).uniform(-.5,.5,(self.t,self.t,self.k))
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
        height,width=received.shape[:2]; x=normalize(received); center=255.5;n=self.n;t=self.t; l=np.einsum('ijk,k->ij',x.astype(np.float32),np.array([.299,.587,.114],np.float32))*np.sqrt(3)
        rad=np.sum(self.ix**2,axis=0)/16.
        # weighted harmonic coherence: high-amplitude host coefficients are more sensitive to gain grid discretization.
        def evaluate(sx,sy,step=.01):
            M=np.array([[sx,0,(1-sx)*center],[0,sy,(1-sy)*center]],np.float32)
            z=l if sx==sy==1 else cv2.warpAffine(l,M,(512,512),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            d=dctn(z.reshape(t,n,t,n).transpose(0,2,1,3),axes=(-2,-1),norm='ortho')[:,:,self.ix[0],self.ix[1]]/self.d
            pos=np.arange(t)*n; vx=(sx*(pos-center)+center>=0)&(sx*(pos+n-1-center)+center<=511);vy=(sy*(pos-center)+center>=0)&(sy*(pos+n-1-center)+center<=511);mask=vy[:,None]&vx[None,:];u=self.u[mask].ravel();v=d[mask].ravel();
            if len(v)<512:return (-1,1,sx,sy,d,mask)
            w=1/(1+(v/18)**2); gains=np.arange(.75,1.451,step,dtype=np.float32); sc=(np.cos(2*np.pi*(v[None,:]/gains[:,None]-u))*w).sum(1)/w.sum(); i=sc.argmax();a=gains[i];score=sc[i]-.04*(1-mask.mean());return (score,a,sx,sy,d,mask)
        identity=evaluate(1,1);best=identity
        native_candidates=[(512/max(width,1),512/max(height,1)),(max(1.,height/width),max(1.,width/height))]
        for sx,sy in native_candidates if self.registration else []:
            if 1<=sx<=2.1 and 1<=sy<=2.1 and max(sx,sy)>1.0001:
                r=evaluate(sx,sy,.002)
                if r[0]>best[0]:best=r
        if self.registration and best[0]<.48:
            candidates=[(s,s) for s in np.arange(1.015,1.301,.015)]+[(s,1) for s in np.arange(1.025,1.826,.025)]+[(1,s) for s in np.arange(1.025,1.826,.025)]
            top=sorted([evaluate(sx,sy,.02) for sx,sy in candidates],key=lambda r:r[0],reverse=True)[:4]
            for item in top:
                _,_,sx,sy,_,_=item
                for ds in [-.015,-.01,-.005,0,.005,.01,.015]:
                    xx=sx+ds if sx!=1 else 1;yy=sy+ds if sy!=1 else 1;c=evaluate(xx,yy,.005)
                    if c[0]>best[0]:best=c
        if best[0]<max(.075,identity[0]+.02):best=identity
        score,a,sx,sy,d,mask=best;v=d[mask];u=self.u[mask];w=1/(1+(v/30)**2)
        # Fit a smooth radial attenuation model; regularize against arbitrary gain changes.
        if not self.attenuation:
            aa0,tt0=a,0.
            self.coverage=float(mask.mean());self.identity_score=float(identity[0])
            return (np.cos(np.pi*(d/aa0-self.u))<0).ravel(),score,aa0,sx,sy,tt0
        g=np.arange(max(.65,a-.03),a+.031,.002); q=np.arange(-.025,.126,.0125); aa,tt=np.meshgrid(g,q); gains=aa.ravel()[:,None]*np.exp(-tt.ravel()[:,None]*rad[None,:]); scores=(np.cos(2*np.pi*(v[None,:,:]/gains[:,None,:]-u))*w).sum((1,2))/w.sum()-.12*np.abs(tt.ravel());j=scores.argmax();aa0=aa.ravel()[j];tt0=tt.ravel()[j]
        if scores[j]<.055: aa0,tt0=1.,0.
        self.coverage=float(mask.mean());self.identity_score=float(identity[0])
        return (np.cos(np.pi*(d/(aa0*np.exp(-tt0*rad))-self.u))<0).ravel(),score,aa0,sx,sy,tt0
