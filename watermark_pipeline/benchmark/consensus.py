"""Encoder-only channel-consensus refinement of a certified local embedding.

The gradients through codecs and resampling are straight-through surrogates.
The finite search is heuristic; no global optimum or general robustness claim.
"""
from io import BytesIO
import numpy as np
from PIL import Image,ImageFilter,ImageEnhance
from scipy.ndimage import gaussian_filter
from .attacks import normalize
from .joint_feasibility import spectral_project
from .integer_projection import budget_realization


def _codec(im,fmt,q):
    with BytesIO() as b:
        im.save(b,format=fmt,quality=q); b.seek(0)
        with Image.open(b) as decoded: return decoded.convert('RGB')


def views(im,channels="individual"):
    x=Image.fromarray(im); resize=lambda a,n:a.resize((n,n),Image.Resampling.LANCZOS)
    images=[_codec(x,'JPEG',82),_codec(x,'WEBP',82),
        _codec(resize(x,416),'JPEG',77),_codec(resize(x,304),'WEBP',77),
        x.filter(ImageFilter.GaussianBlur(.75)),ImageEnhance.Contrast(x).enhance(1.05)]
    if channels=='ordered':
        # Encoder-only representative ordered chains; not test cases or a
        # receiver preprocessor. Include both orders of the same operations.
        images.extend([_codec(resize(_codec(x,'JPEG',84),384),'WEBP',79),
                       _codec(_codec(resize(x,384),'WEBP',79),'JPEG',84)])
    elif channels!='individual': raise ValueError('Unknown consensus channel bank')
    return [normalize(np.array(a)) for a in images]


def gradient(model,y,bits):
    from .proposal import scales,parity,_BAND_REFS
    p=model.profile; s=model.spectrum(y); a=scales(s,p); m=abs(s[p._index_tuple]); z=m/a
    sign=1-2*bits.astype(float); theta=np.pi*z/p.delta
    dz=-sign*np.pi/p.delta*np.sin(theta); dm=dz/a; g=np.zeros_like(s); v=s[p._index_tuple]
    g[p._index_tuple]=.5*dm*np.divide(v,m,out=np.ones_like(v),where=m>0)
    for j,ri in enumerate(_BAND_REFS):
        q=p._carrier_groups[j]; r=s[ri]; rr=abs(r)
        dref=-np.sum(dz[q]*z[q]/a[q])/(len(r)*p._band_units[j])
        g[ri]=.5*dref*np.divide(r,rr,out=np.ones_like(r),where=rr>0)
    return model.inverse(g),float(np.mean(sign*np.cos(theta))),float(np.mean(parity(z,p.delta)!=bits))


def refine(model,host,watermark,base):
    from .proposal import ROOT3,rgb_sse,raw_bands,parity
    p=model.profile; bits=(np.asarray(watermark).ravel()>0).astype(np.uint8)
    hard=rgb_sse(host,base); orig=model.spectrum(host); ss=model.spectrum(base)
    centres=np.floor(model.observe_exact(base)/p.delta+.5)*p.delta
    floors=np.maximum(raw_bands(ss)/p._band_units*.01,1e-8)
    phase=np.divide(ss,abs(ss),out=np.ones_like(ss),where=abs(ss)>0)
    hsum=host.sum(2,dtype=np.uint16).astype(float)
    def field(y): return (y.sum(2,dtype=np.uint16).astype(float)-hsum)/ROOT3
    channels=p.metadata.get('consensus_channels','individual')
    # Single-entry identity cache: immutable candidate arrays within refine only.
    cache=[None,None]
    def entries(y):
        if cache[0] is not y:
            cache[:]=[y,[gradient(model,v,bits) for v in views(y,channels)]]
        return cache[1]
    def score(y): return np.mean([v[1:] for v in entries(y)],axis=0)
    def exact(y): return np.array_equal(parity(model.observe(y),p.delta),bits) and np.array_equal(parity(model.observe_exact(y),p.delta),bits)
    best=base; accepted_count=attempts=0; bscore=score(base); bestscore=bscore[0]; last=bscore
    for it in range(8):

        grads=[]
        for k,(g,_,_) in enumerate(entries(best)):
            if k==4: g=gaussian_filter(g,.75)
            grads.append(g/max(np.linalg.norm(g),1e-12))
        g=np.mean(grads,axis=0); g=g/max(np.linalg.norm(g),1e-12); f0=field(best); accepted=False
        for eta in (.18,.09,.045):
            attempts+=1; f=f0+eta*np.sqrt(hard)*g
            for j in range(4):
                sp=orig+model.forward(f); sp=spectral_project(sp,p,centres,p.delta*.06,floors,phase)
                f=model.inverse(sp-orig); cand,e,_=budget_realization(host,f,hard); f=field(cand)
                if exact(cand): break
            else: continue
            if rgb_sse(host,cand)>hard: raise ArithmeticError('Consensus RGB budget exceeded')
            cscore=score(cand)
            if cscore[0]>bestscore+1e-6 and cscore[1]<=bscore[1]+1e-9:
                best=cand; bestscore=cscore[0]; last=cscore; accepted=True; accepted_count+=1; break
        if not accepted: break
    if not exact(best) or rgb_sse(host,best)>hard: raise ArithmeticError('Final consensus certificate failed')
    return best,dict(consensus_attempts=attempts,consensus_accepted=accepted_count,
        consensus_initial_rgb_sse=int(hard),consensus_initial_training_cosine=float(bscore[0]),
        consensus_final_training_cosine=float(last[0]),consensus_initial_training_ber=float(bscore[1]),
        consensus_final_training_ber=float(last[1]))
