"""Bounded, message-independent canonical receiver.
Same search for positives, negatives and wrong keys. No attack labels or reference
bits are used. Screening is approximate; accepted candidates are fitted on one
checkerboard and validated on the other. No global registration guarantee.
"""
from functools import lru_cache
import numpy as np
import cv2
from scipy.fft import dctn

@lru_cache(maxsize=4)
def geometry(n,screen_blocks=96):
    t=512//n; pos=np.arange(t)*n; xx,yy=np.meshgrid(pos,pos)
    corners=np.stack([np.stack([xx+dx,yy+dy],-1) for dx,dy in ((0,0),(n-1,0),(0,n-1),(n-1,n-1))],-2)
    split=np.indices((t,t)).sum(0)%2==0
    idx=np.random.default_rng(20261213).choice(np.flatnonzero(split),min(screen_blocks,split.sum()),replace=False)
    by,bx=np.unravel_index(idx,(t,t)); xx0=(bx[:,None,None]*n+np.arange(n)[None,None,:]+np.zeros((1,n,1))).astype(np.float32); yy0=(by[:,None,None]*n+np.arange(n)[None,:,None]+np.zeros((1,1,n))).astype(np.float32)
    return corners,split,by,bx,xx0,yy0

def matrix(A,shift=(0,0),centered=True):
    c=np.full(2,255.5);return np.column_stack([A,c-A@c+shift if centered else shift]).astype(np.float32)

@lru_cache(maxsize=1)
def candidates():
    I=np.eye(2); crop=[matrix(np.diag([s,s])) for s in np.arange(1.015,1.301,.015)]
    crop += [matrix(np.diag([s,1])) for s in np.arange(1.025,1.826,.025)] + [matrix(np.diag([1,s])) for s in np.arange(1.025,1.826,.025)]
    affine=[]
    for deg in np.arange(-3,3.01,.5):
        if deg:
            r=np.deg2rad(deg);affine.append(matrix(np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])))
    for sh in np.arange(-.035,.0351,.005):
        if abs(sh)>1e-7:
            A=I.copy();A[0,1]=sh;affine.extend([matrix(A,centered=False),matrix(A)])
    trans=[matrix(I,(dx,dy)) for dx in range(-12,13,2) for dy in range(-12,13,2) if dx or dy]
    return crop,affine,trans

@lru_cache(maxsize=768)
def screen_map(n,H,W,values):
    M=np.array(values,np.float32).reshape(2,3);_,_,_,_,xx,yy=geometry(n)
    ratio=np.array([W/512,H/512],np.float32)
    mx=(M[0,0]*xx+M[0,1]*yy+M[0,2])*ratio[0]+(ratio[0]-1)/2
    my=(M[1,0]*xx+M[1,1]*yy+M[1,2])*ratio[1]+(ratio[1]-1)/2
    # OpenCV's fixed point representation uses its same interpolation table.
    return cv2.convertMaps(mx.reshape(-1,n),my.reshape(-1,n),cv2.CV_16SC2)

def coherence(v,u,g,tt,rad,coverage):
    # Float32 limits temporary allocations. Chunk gain/attenuation hypotheses
    # to bound memory per worker (no float64 3-D broadcast at full grid size).
    v=np.asarray(v,np.float32);u=np.asarray(u,np.float32);g=np.asarray(g,np.float32);tt=np.asarray(tt,np.float32)
    if not v.size:return np.full(len(g),-np.inf)
    w=1/(1+(v/30)**2);den=w.sum(dtype=np.float64);out=[]
    for a in range(0,len(g),32):
        b=a+32; gain=g[a:b,None]*np.exp(-tt[a:b,None]*rad[None,:]);q=v[None,:,:]/gain[:,None,:]-u
        out.extend((np.cos(np.float32(2*np.pi)*q)*w).sum((1,2),dtype=np.float64)/den-.04*(1-coverage)-.12*np.abs(tt[a:b]))
    return np.asarray(out)

def decode(m,img):
    n,t=m.n,m.t;H,W=img.shape[:2];rad=(np.sum(m.ix**2,axis=0)/16.).astype(np.float32)
    l=np.einsum('ijk,k->ij',np.asarray(img,dtype=np.float32),np.array([.299,.587,.114],np.float32))*np.float32(np.sqrt(3))
    corners,split,by,bx,xx0,yy0=geometry(n);u0=m.u[by,bx];ratio=np.array([W/512,H/512],np.float32)
    def valid(M,points):
        pts=points@M[:,:2].T+M[:,2];return np.all((pts>=-1e-5)&(pts<=511+1e-5),axis=(-1,-2))
    def obs(M):
        mask=valid(M,corners);M2=M*ratio[:,None];M2[:,2]+=(ratio-1)/2
        z=l if H==W==512 and np.array_equal(M,matrix(np.eye(2))) else cv2.warpAffine(l,M2,(512,512),flags=m.interp|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
        d=dctn(z.reshape(t,n,t,n).transpose(0,2,1,3),axes=(-2,-1),norm='ortho')[:,:,m.ix[0],m.ix[1]]/m.d
        return d,mask
    def fit(M,gs,taus,train=None):
        d,mask=obs(M);sel=mask if train is None else mask&(split if train else ~split)
        gg,qq=np.meshgrid(gs,taus);gg=gg.ravel();qq=qq.ravel();sc=coherence(d[sel],m.u[sel],gg,qq,rad,mask.mean());j=sc.argmax()
        return (float(sc[j]),float(gg[j]),float(qq[j]),M,d,mask)
    translation_fields=None
    def get_translation_fields():
        # Integer translation is a sliding DCT. Compute each low-frequency
        # carrier response once by separable correlation, then sample at the
        # translated block origins. No repeated resampling of every patch.
        nonlocal translation_fields
        if translation_fields is None:
            M2=matrix(np.eye(2))*ratio[:,None];M2[:,2]+=(ratio-1)/2
            base=l if H==W==512 else cv2.warpAffine(l,M2,(512,512),flags=m.interp|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            k=np.arange(n,dtype=np.float64);basis=np.cos(np.pi*(k[None,:]+.5)*k[:,None]/n)*np.sqrt(2/n);basis[0]/=np.sqrt(2)
            translation_fields=np.stack([cv2.sepFilter2D(base,cv2.CV_32F,basis[j].astype(np.float32),basis[i].astype(np.float32),anchor=(0,0),borderType=cv2.BORDER_REPLICATE) for i,j in m.ix.T],axis=-1)
        return translation_fields
    def translation_coords(M):
        dx,dy=np.rint(M[:,2]).astype(int);return get_translation_fields()[np.clip(by*n+dy,0,511),np.clip(bx*n+dx,0,511)]
    def translation_screen(gs):
        # Evaluate every integer offset in the same bounded window. Batch the
        # score calculation; unlike the old even-grid search, odd offsets do
        # not depend on a nearby even offset making the shortlist.
        offsets=np.array([(dx,dy) for dx in range(-12,13) for dy in range(-12,13) if dx or dy],dtype=int)
        field=get_translation_fields();out=[]
        for start in range(0,len(offsets),64):
            a=offsets[start:start+64];xs=bx[None,:]*n+a[:,0,None];ys=by[None,:]*n+a[:,1,None]
            ok=(xs>=0)&(xs+n<=512)&(ys>=0)&(ys+n<=512)
            v=(field[np.clip(ys,0,511),np.clip(xs,0,511)]/m.d).astype(np.float32);w=(1/(1+(v/30)**2))*ok[:,:,None]
            q=v[:,None,:,:]/gs[None,:,None,None]-u0.astype(np.float32)[None,None,:,:]
            sc=(np.cos(np.float32(2*np.pi)*q)*w[:,None,:,:]).sum((2,3),dtype=np.float64)/np.maximum(w.sum((1,2),dtype=np.float64)[:,None],1e-12)-.04*(1-ok.mean(1)[:,None]);j=sc.argmax(1)
            for off,i,score,valid_n in zip(a,j,sc[np.arange(len(a)),j],ok.sum(1)):
                if valid_n>=16:out.append((float(score),float(gs[i]),matrix(np.eye(2),tuple(off))))
        return out
    def screen(M,gs,tau=0.):
        ok=valid(M,corners[by,bx]);
        if ok.sum()<16:return -np.inf,1.,M
        if M[0,0]==M[1,1]==1 and M[0,1]==M[1,0]==0 and np.allclose(M[:,2],np.rint(M[:,2])):
            v=translation_coords(M)[ok]/m.d
        else:
            mx,my=screen_map(n,H,W,tuple(M.ravel()))
            z=cv2.remap(l,mx,my,m.interp,borderMode=cv2.BORDER_REPLICATE).reshape(-1,n,n)
            v=dctn(z,axes=(-2,-1),norm='ortho')[:,m.ix[0],m.ix[1]][ok]/m.d
        s=coherence(v,u0[ok],gs,np.full(len(gs),tau),rad,ok.mean());j=s.argmax();return float(s[j]),float(gs[j]),M
    zero=[0.]; I=matrix(np.eye(2));gains=np.arange(.75,1.451,.01,dtype=np.float32)
    identity=fit(I,gains,zero);best=identity
    if m.registration:
        for sx,sy in [(512/max(W,1),512/max(H,1)),(max(1.,H/W),max(1.,W/H))]:
            if 1<=sx<=2.1 and 1<=sy<=2.1 and max(sx,sy)>1.0001:
                r=fit(matrix(np.diag([sx,sy])),gains,zero)
                if r[0]>best[0]:best=r
        if best[0]<.48:
            crop,affine,trans=candidates(); gs=np.unique(np.r_[.8,.9,1.,1.1,1.2,best[1]]).astype(np.float32)
            # Crop candidates compete with identity using the full score after screening.
            top=sorted((screen(M,gs) for M in crop),key=lambda a:a[0],reverse=True)[:4]
            for _,g,M in top:
                sx,sy=M[0,0],M[1,1]
                for ds in (-.01,0,.01):
                    MM=matrix(np.diag([sx+ds if sx!=1 else 1,sy+ds if sy!=1 else 1]));r=fit(MM,np.arange(max(.65,g-.07),g+.071,.01),zero)
                    if r[0]>best[0]:best=r
            if best[0]<max(.075,identity[0]+.02):best=identity
            # If no strong canonical crop alignment, search rotations/shears/translations.
            if best[0]<.48:
                top=[screen(M,gs) for M in affine]+translation_screen(gs)
                ref=[coherence(best[4][best[5] & s],m.u[best[5]&s],[best[1]],[0.],rad,best[5].mean())[0] for s in (split,~split)]
                for _,g,M in sorted(top,key=lambda a:a[0],reverse=True)[:3]:
                    r=fit(M,np.arange(max(.65,g-.06),g+.061,.005),[0.,.025,.05] if m.attenuation else zero,True)
                    sel=r[5]&~split;val=coherence(r[4][sel],m.u[sel],[r[1]],[r[2]],rad,r[5].mean())[0]
                    if r[0]>max(.15,ref[0]+.035) and val>max(.15,ref[1]+.035):
                        best=r;break
    score,a,tau,M,d,mask=best
    if m.attenuation:
        # Refine gain on the selected geometry only. Keep independent affine
        # validation: do not refit on validation blocks after accepting affine.
        if abs(M[0,1])+abs(M[1,0])<1e-7 and np.allclose(M[:,2],255.5-M[:,:2]@np.full(2,255.5)):
            gg,qq=np.meshgrid(np.arange(max(.65,a-.03),a+.031,.002),np.arange(-.025,.126,.0125));gg=gg.ravel();qq=qq.ravel()
            sc=coherence(d[mask],m.u[mask],gg,qq,rad,mask.mean());j=sc.argmax()
            a,tau=(float(gg[j]),float(qq[j])) if sc[j]>=.055 else (1.,0.)
    m.coverage=float(mask.mean());m.identity_score=float(identity[0]);m.alignment=M.tolist()
    return (np.cos(np.pi*(d/(a*np.exp(-tau*rad))-m.u))<0).ravel(),score,a,float(M[0,0]),float(M[1,1]),tau
