"""Paper-guided image adapters, not certified native-paper reproductions.
All methods accept and return the common 512x512 RGB / 4096-bit protocol.
See docs/baseline_references.md for adaptations and receiver contracts.
"""
import numpy as np
from scipy.fft import dctn, idctn, rfft2, irfft2, fft2, ifft2
from .attacks import normalize
from watermark_pipeline.baselines.methods.hess_nha2023 import _arnold_index


def _bits(wm):
    b=(np.asarray(wm).ravel()>0).astype(np.uint8)
    if b.size!=4096: raise ValueError('Expected 4096 net bits')
    return b

def _image(b): return (np.asarray(b,dtype=np.uint8).reshape(64,64)*255)
def _blocks(x,n):
    h,w=x.shape[-2:]; return x.reshape(*x.shape[:-2],h//n,n,w//n,n).swapaxes(-3,-2).reshape(*x.shape[:-2],h*w//(n*n),n,n)
def _unblocks(x,h,w):
    n=x.shape[-1]; return x.reshape(*x.shape[:-3],h//n,w//n,n,n).swapaxes(-3,-2).reshape(*x.shape[:-3],h,w)

def _rgb_luma(x): return x.astype(float)@np.array([.299,.587,.114])
def _synthesize(x,y,new): return np.clip(np.rint(x.astype(float)+(new-y)[...,None]),0,255).astype(np.uint8)

# Periodic CDF 9/7 lifting (biorthogonal); avoids an optional wavelet
# runtime dependency and keeps the transform/inverse fully reproducible.
_LIFT=(-1.586134342059924,-.052980118572961,.882911075530934,.443506852043971)
_K=1.1496043988602418

def _split97(x,axis):
    x=np.moveaxis(x,axis,-1); even=x[...,::2].copy(); odd=x[...,1::2].copy()
    for j,a in enumerate(_LIFT):
        if j%2==0: odd+=a*(even+np.roll(even,-1,axis=-1))
        else: even+=a*(odd+np.roll(odd,1,axis=-1))
    return np.moveaxis(even*_K,-1,axis),np.moveaxis(odd/_K,-1,axis)

def _merge97(lo,hi,axis):
    even=np.moveaxis(lo,axis,-1).copy()/_K; odd=np.moveaxis(hi,axis,-1).copy()*_K
    for j in range(3,-1,-1):
        a=_LIFT[j]
        if j%2==0: odd-=a*(even+np.roll(even,-1,axis=-1))
        else: even-=a*(odd+np.roll(odd,1,axis=-1))
    y=np.empty((*even.shape[:-1],2*even.shape[-1])); y[...,::2]=even; y[...,1::2]=odd
    return np.moveaxis(y,-1,axis)

def _dwt97(x):
    lo,hi=_split97(x,-1); ll,h=_split97(lo,-2); v,d=_split97(hi,-2); return ll,(h,v,d)

def _idwt97(ll,detail):
    h,v,d=detail; return _merge97(_merge97(ll,h,-2),_merge97(v,d,-2),-1)

def _decompose(x):
    detail=[]
    for _ in range(3): x,d=_dwt97(x); detail.append(d)
    return [x,*detail[::-1]]

def _reconstruct(c):
    x=c[0]
    for detail in c[1:]: x=_idwt97(x,detail)
    return x

class EntropyLQIM:
    """Liu et al., Entropy 20:945 (2018), Eqs. (1)-(5).
    Periodized biorthogonal 9/7 wavelets; the receiver retains the selected block order.
    Magnitude companding with sign preservation; public fixed mu and scale.
    """
    method_id='entropy_lqim2018'; name='Entropy-LQIM (paper-guided, block map)'; is_blind=False
    def __init__(self,delta=.07,alpha=.75,mu=7.52,scale=200.):
        self.delta=float(delta); self.alpha=float(alpha); self.mu=float(mu); self.scale=float(scale)
        if not (self.delta>0 and .5<self.alpha<=1 and self.mu>0 and self.scale>0): raise ValueError('Invalid LQIM parameters')
    def _analysis(self,image,selected=None):
        x=normalize(image); y=_rgb_luma(x); blocks=_blocks(y,32)
        gray=np.rint(blocks).astype(np.int64).reshape(256,-1)
        hist=np.bincount((gray+256*np.arange(256)[:,None]).ravel(),minlength=256*256).reshape(256,256)/1024
        ent=-np.sum(hist*np.log2(np.maximum(hist,1e-30)),axis=1)
        ix=np.argsort(-ent,kind='stable')[:32] if selected is None else np.asarray(selected,dtype=int)
        if ix.shape!=(32,) or len(np.unique(ix))!=32 or np.any(ix<0) or np.any(ix>=256): raise ValueError("Invalid selected-block map")
        coeff=_decompose(blocks[ix])
        h,v,_=coeff[2]; z=np.stack((h,v),axis=1)
        return x,y,blocks,ix,coeff,z
    def _compand(self,z): return np.log1p(self.mu*np.abs(z)/self.scale)/np.log1p(self.mu)
    def _centres(self,c,b):
        # Binary shifted lattices of Eq. (3); restrict the magnitude to >=0.
        offset=np.where(b==0,.25,.75)
        return self.delta*(offset+np.maximum(0,np.rint(c/self.delta-offset)))
    def embed(self,host,wm):
        x,y,blocks,ix,coeff,z=self._analysis(host); c=self._compand(z); b=_bits(wm).reshape(c.shape)
        target=c+self.alpha*(self._centres(c,b)-c)
        new=np.where(z<0,-1.,1.)*self.scale/self.mu*np.expm1(np.log1p(self.mu)*np.abs(target))
        coeff[2]=(new[:,0],new[:,1],coeff[2][2]); blocks[ix]=_reconstruct(coeff)
        return _synthesize(x,y,_unblocks(blocks,512,512)),{"selected_blocks":ix.tolist()}
    def extract(self,image,key=None,*,host_rgb=None):
        if key is None: raise ValueError("Entropy-LQIM requires the selected-block map")
        c=self._compand(self._analysis(image,key["selected_blocks"])[-1]); return _image(abs(c-self._centres(c,1))<abs(c-self._centres(c,0)))


def difference_bits(z,t):
    return (((z>=0)&(z<t))|(z< -t)).astype(np.uint8)

def difference_targets(z,b,t,guard,step):
    """Fig. 4 guarded regions. Quantized offset in direction of nearest region.
    Source's printed piecewise conditions overlap; this is an explicit
    interpretation, using bounded step and clipping to the selected interval.
    """
    a=np.where(b==0,np.clip(z,-t+guard,-guard),np.clip(z,guard,t-guard))
    c=np.where(b==0,np.maximum(z,t+guard),np.minimum(z,-t-guard))
    target=np.where(abs(a-z)<=abs(c-z),a,c)
    ok=np.where(b==0,((z>=-t+guard)&(z<=-guard))|(z>=t+guard),((z>=guard)&(z<=t-guard))|(z<=-t-guard))
    # Approximate adaptive offset increments without unbounded loops.
    move=np.sign(target-z)*np.ceil(abs(target-z)/step)*step
    trial=z+move
    trial_ok=np.where(b==0,((trial>=-t+guard)&(trial<=-guard))|(trial>=t+guard),((trial>=guard)&(trial<=t-guard))|(trial<=-t-guard))
    return np.where(ok,z,np.where(trial_ok,trial,target))

class InterblockDCT:
    """Zhu et al., Electronics 12:4117 (2023), Fig. 4, Eqs. (1)-(4).
    Four-region decision; 2x2 cyclic block adjacency; independent reference
    and correction coefficients. Repeated RGB payload with majority vote.
    """
    method_id='interblock_dct2023'; name='Inter-block DCT (paper-guided)'; is_blind=True
    def __init__(self,delta=40.,guard=14.,offset=1.):
        self.delta=float(delta); self.guard=float(guard); self.offset=float(offset)
        if not 0<self.guard<self.delta/2 or self.offset<=0: raise ValueError('Invalid difference regions')
        i,j=np.indices((64,64)); # LR, RD, RL, DU within each 2x2 group
        ni=i+np.where((j%2==1)&(i%2==0),1,np.where((j%2==0)&(i%2==1),-1,0))
        nj=j+np.where((i%2==0)&(j%2==0),1,np.where((i%2==1)&(j%2==1),-1,0))
        self.neighbor=(ni*64+nj).ravel(); self.perm=_arnold_index(64,10)
    def _analysis(self,image):
        x=normalize(image); s=dctn(_blocks(x.transpose(2,0,1).astype(float)-128,8),axes=(-2,-1),norm='ortho'); return x,s
    def _diff(self,s): return s[...,2,3]-s[:,self.neighbor,3,2]
    def embed(self,host,wm):
        x,s=self._analysis(host); b=_bits(wm); scrambled=np.empty_like(b); scrambled[self.perm]=b
        z=self._diff(s); dc=s[...,0,0]; med=np.median(np.stack([s[...,i,j] for i,j in [(0,1),(1,0),(2,0),(1,1),(0,2),(0,3),(1,2),(2,1),(3,0)]],axis=-1),axis=-1)
        step=np.abs(self.offset*np.divide(dc-med,dc,out=np.zeros_like(dc),where=np.abs(dc)>1e-8))
        # Eq. (2) undefined at DC=0; finite offset only for degenerate blocks.
        step=np.where((step>1e-8)&np.isfinite(step),step,self.offset)
        target=difference_targets(z,scrambled,self.delta,self.guard,step)
        s[...,2,3]+=target-z
        y=_unblocks(idctn(s,axes=(-2,-1),norm='ortho'),512,512).transpose(1,2,0)+128
        return np.clip(np.rint(y),0,255).astype(np.uint8),None
    def extract(self,image,key=None,*,host_rgb=None):
        z=self._diff(self._analysis(image)[1]); return _image((difference_bits(z,self.delta).sum(axis=0)>=2)[self.perm])

def pn_correlation(v,pn):
    """Eq. (14): centered normalized correlation, deterministic zero-variance ties."""
    v=np.asarray(v,float); pn=np.asarray(pn,float); v=v-v.mean(1,keepdims=True); pn=pn-pn.mean(1,keepdims=True)
    denom=np.linalg.norm(v,axis=1)[:,None]*np.linalg.norm(pn,axis=1)[None,:]
    return np.divide(v@pn.T,denom,out=np.zeros((len(v),len(pn))),where=denom>0)

class HamidiDFTDCT:
    """Hamidi et al., MTAP (2018), Algorithms 1-2, Eq. (12)-(14).
    Half-spectrum independent real-image coefficients, two orthogonal PN
    pairs per magnitude DCT block for the common 4096-bit capacity.
    This capacity adaptation is not the original full-spectrum configuration.
    """
    method_id='hamidi_dft_dct2018'; name='DFT-DCT (capacity adaptation)'; is_blind=True
    def __init__(self,delta=18.75,seed=1701,rounds=24):
        self.delta=float(delta); self.seed=int(seed)
        if self.delta<=0: raise ValueError('Positive spread strength required')
        self.positions=[[(1,3),(2,2),(3,1),(0,4),(4,0),(2,3),(3,2),(1,4)],[(4,1),(0,5),(5,0),(2,4),(4,2),(1,5),(5,1),(3,3)]]
        rng=np.random.default_rng(seed); self.pn=[]
        for _ in range(2):
            # Two balanced, orthogonal +/-1 codewords.
            a=np.array([1,1,1,1,-1,-1,-1,-1]); b=np.array([1,1,-1,-1,1,1,-1,-1]); perm=rng.permutation(8)
            self.pn.append(np.stack([a[perm],b[perm]]))
        self.perm=_arnold_index(64,int(rounds))
    def _analysis(self,image):
        x=normalize(image); y=_rgb_luma(x); f=rfft2(y,norm='ortho',workers=1); a=abs(f); s=dctn(_blocks(a[:,1:257],8),axes=(-2,-1),norm='ortho'); return x,y,f,a,s
    def embed(self,host,wm):
        x,y,f,a,s=self._analysis(host); b=_bits(wm); scrambled=np.empty_like(b); scrambled[self.perm]=b; scrambled=scrambled.reshape(-1,2)
        for j,positions in enumerate(self.positions):
            for k,(u,v) in enumerate(positions): s[:,u,v]+=self.delta*self.pn[j][scrambled[:,j],k]
        mag=np.maximum(_unblocks(idctn(s,axes=(-2,-1),norm='ortho'),512,256),0.)
        # The Nyquist column must preserve vertical Hermitian symmetry.
        mag[:,-1]=(mag[:,-1]+mag[(-np.arange(512))%512,-1])/2
        phase=np.divide(f,a,out=np.ones_like(f),where=a>0); f[:,1:257]=mag*phase[:,1:257]
        return _synthesize(x,y,irfft2(f,s=(512,512),norm='ortho',workers=1)),None
    def extract(self,image,key=None,*,host_rgb=None):
        s=self._analysis(image)[-1]; scores=[]
        for j,positions in enumerate(self.positions):
            v=np.stack([s[:,u,k] for u,k in positions],axis=1); scores.append(np.argmax(pn_correlation(v,self.pn[j]),axis=1))
        return _image(np.stack(scores,axis=1).ravel()[self.perm])


class HamidiFullSpectrumCheck(HamidiDFTDCT):
    """Algorithms 1–2, one PN-coded bit per full 8x8 magnitude block.

    The source does not specify how independent modifications preserve Hermitian
    symmetry. We take the real inverse DFT (orthogonal projection to real image)
    and measure the residual. This is a source-shaped check, not certified
    author-code equivalence. It is never an additional ranked method.
    """
    name='Hamidi full-spectrum source-structure check'
    def _analysis(self,image):
        x=normalize(image); y=_rgb_luma(x); f=fft2(y,norm='ortho',workers=1)
        a=abs(f); s=dctn(_blocks(a,8),axes=(-2,-1),norm='ortho')
        return x,y,f,a,s
    def embed(self,host,wm):
        x,y,f,a,s=self._analysis(host); b=_bits(wm); scrambled=np.empty_like(b); scrambled[self.perm]=b
        for k,(u,v) in enumerate(self.positions[0]): s[:,u,v]+=self.delta*self.pn[0][scrambled,k]
        # Equation 13, followed by real-valued image realization.
        mag=_unblocks(idctn(s,axes=(-2,-1),norm='ortho'),512,512)
        phase=np.divide(f,a,out=np.ones_like(f),where=a>0)
        raw=ifft2(mag*phase,norm='ortho',workers=1)
        self.imaginary_energy=float(np.sum(raw.imag**2))
        return _synthesize(x,y,raw.real),None
    def extract(self,image,key=None,*,host_rgb=None):
        s=self._analysis(image)[-1]; v=np.stack([s[:,u,k] for u,k in self.positions[0]],axis=1)
        return _image(np.argmax(pn_correlation(v,self.pn[0]),axis=1)[self.perm])
