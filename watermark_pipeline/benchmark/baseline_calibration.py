"""Equal development-only calibration opportunity; explicit unmatched points."""
import numpy as np
from .attacks import normal60,apply_normal,normalize
from .workflows import operational24
from .proposal import balanced
from watermark_pipeline.shared.metrics import psnr,ber

TARGETS=(35,40,45,50)
MAIN_TARGET=45.0  # quality floor, not a matching target
TOLERANCE=0.5  # development mean PSNR only

def grid(mid):
    if mid=='dc_dm': return [{'delta':d,'alpha':a} for d in (8,14,22,32,48) for a in (.65,.8)]
    if mid=='hess_nha2023': return [{'quantization_step':d,'alpha':a} for d in (10,15,25,40,65,90) for a in (3.2,) if a<d/2]
    if mid=='camd_qim2024': return [{'delta':d,'epsilon':d*f} for d in (8,14,20,28,40) for f in (.15,.25)]
    if mid=='hahn_dm2026': return [{'delta':d} for d in (15,25,35,45,60,80,110,150)]
    if mid=='entropy_lqim2018': return [{'delta':d,'alpha':a} for d in (.04,.07,.10,.16,.24,.36) for a in (.75,.9)]
    if mid=='interblock_dct2023': return [{'delta':d,'guard':d*.35} for d in (6,10,16,24,32,40,56,80)]
    if mid=='hamidi_dft_dct2018': return [{'delta':d} for d in (.25,.5,1,2,4,8,12,18.75,20)]
    raise KeyError(mid)

def tune(hosts,engine,seed=42,watermarks=None,checkpoint_dir=None):
    from .runner import make_baseline
    from .fast_runtime import FAST_METHODS
    if not hosts: raise ValueError('No development validation hosts')
    if watermarks is None:
        from pathlib import Path
        from .data import payloads
        watermarks=[w for _,w in payloads(Path(__file__).resolve().parents[2])]
    ims=[(x,w) for x in hosts for w in watermarks]
    normals=[c for c in normal60() if c.id in {'N02','N14','N26'}]
    flows=[c for c in operational24() if c.id in {'R02','R08','R17'}]
    from pathlib import Path
    import hashlib,json
    from .runner import stable,code_hash,environment
    from .fast_runtime import atomic_json
    if checkpoint_dir is not None:
        digest=lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
        checkpoint_dir=Path(checkpoint_dir)/stable([code_hash(),environment(),seed,[digest(x) for x in hosts],[digest(w) for w in watermarks]])
        checkpoint_dir.mkdir(parents=True,exist_ok=True)
    records=[]; choices={str(d):{} for d in (*TARGETS,MAIN_TARGET)}
    for mid in FAST_METHODS[1:]:
        checkpoint=checkpoint_dir/f'{mid}.json' if checkpoint_dir is not None else None
        if checkpoint is not None and checkpoint.exists():
            saved=json.loads(checkpoint.read_text())
            records.extend(saved['records'])
            for db,row in saved['choices'].items(): choices[db][mid]=row
            print('Reused baseline calibration:',mid,flush=True)
            continue
        offset=len(records)
        measured=[]
        for params in grid(mid):

            row={'method':mid,'parameters':params,'dev_hosts':len(hosts),'dev_host_payload_pairs':len(ims),'failures':0,'status':'complete'}
            ys=[]; qualities=[]; clean=[]
            try:
                m=make_baseline(mid,params)
                for x,w in ims:

                    y,k=m.embed(x,w); pred=m.extract(y,k); qualities.append(psnr(x,y)); clean.append(ber(w,pred)); ys.append((y,k,w))
                row.update(dev_psnr=float(np.mean(qualities)),dev_min_psnr=float(np.min(qualities)),dev_clean_ber=float(np.mean(clean)))
                if not np.isfinite(row['dev_psnr']): raise ValueError('Nonfinite PSNR')
                measured.append((row,m,ys))
            except TimeoutError: raise
            except Exception as exc: row.update(status='failed',error=f'{type(exc).__name__}: {exc}',failures=len(ims)-len(ys))
            records.append(row)
        if not measured: continue
        # Screen fidelity first, then evaluate up to two candidates at each target.
        shortlisted={}
        for db in (MAIN_TARGET,):
            ordered=sorted(measured,key=lambda v:(abs(v[0]['dev_psnr']-db),v[0]['dev_clean_ber']))
            # Main: evaluate every successful grid candidate; do not pre-screen by
            # proximity to a preferred PSNR. Below-floor candidates remain visible.
            shortlist=measured if db==MAIN_TARGET else ([v for v in ordered if abs(v[0]['dev_psnr']-db)<=TOLERANCE] or ordered[:2])
            for row,m,ys in shortlist:
                if 'dev_balanced_ber' not in row:

                    try:
                        err=[]
                        for j,(y,k,w) in enumerate(ys):

                            n=np.mean([ber(w,m.extract(normalize(apply_normal(y,c,seed+j)),k)) for c in normals]); o=np.mean([ber(w,m.extract(normalize(engine.apply(y,c)[0]),k)) for c in flows]); err.append((n,o))
                        row.update(dev_normal_ber=float(np.mean(np.asarray(err)[:,0])),dev_operational_ber=float(np.mean(np.asarray(err)[:,1])),dev_balanced_ber=float(np.mean(err)))
                    except TimeoutError: raise
                    except Exception as exc: row.update(dev_balanced_ber=1.,attack_error=f'{type(exc).__name__}: {exc}')
            # At matched quality prefer reliability and robustness. Unmatched
            # points remain visible, but are not claimed to be matched.
            def quality(r):
                return True if db==MAIN_TARGET else abs(r['dev_psnr']-db)<=TOLERANCE
            def ranking(v):
                r=v[0]
                return ('attack_error' in r, r['dev_clean_ber']>.001, not quality(r),r['dev_balanced_ber'],r['dev_clean_ber'],-r['dev_psnr'])
            row=min(shortlist,key=ranking)[0]
            choices[str(db)][mid]={'parameters':row['parameters'],'dev_psnr':row['dev_psnr'],'dev_min_psnr':row['dev_min_psnr'],'selection_policy':'minimum_balanced_ber_no_quality_floor' if db==MAIN_TARGET else 'quality_interval','dev_clean_ber':row['dev_clean_ber'],'dev_balanced_ber':row['dev_balanced_ber'],'supported_on_development':bool(quality(row) and row['dev_clean_ber']<=.001 and 'attack_error' not in row),'quality_supported':bool(quality(row)),'clean_recovery_supported':bool(row['dev_clean_ber']<=.001)}
        # Match each target using a measured, bounded adaptive search. The pilot
        # parameters only initialize the search; no pilot measurement is reused.
        seed_profiles=json.loads((Path(__file__).resolve().parents[2]/'configs/matched_seed_profiles.json').read_text())[mid]
        cache={stable(r['parameters']):r for r,m,ys in measured}
        def measure(params):
            key=stable(params)
            if key in cache:return cache[key]
            row={'method':mid,'parameters':params,'dev_hosts':len(hosts),'dev_host_payload_pairs':len(ims),'status':'complete','failures':0,'scope':'matched_fidelity_refinement'}
            try:
                m=make_baseline(mid,params);qs=[];errs=[]
                for x,w in ims:
                    y,k=m.embed(x,w);qs.append(psnr(x,y));errs.append(ber(w,m.extract(y,k)))
                row.update(dev_psnr=float(np.mean(qs)),dev_min_psnr=float(np.min(qs)),dev_clean_ber=float(np.mean(errs)))
                if not np.isfinite(row['dev_psnr']):raise ValueError('Nonfinite PSNR')
                cache[key]=row
            except Exception as exc:row.update(status='failed',error=f'{type(exc).__name__}: {exc}')
            records.append(row);return row
        for target in TARGETS:
            params=dict(seed_profiles[str(target)]);strength='quantization_step' if mid=='hess_nha2023' else 'delta'
            for _ in range(5):
                row=measure(params)
                if row['status']!='complete':break
                if abs(row['dev_psnr']-target)<=.20:break
                factor=float(np.clip(10**((row['dev_psnr']-target)/20),.45,2.2));params=dict(params);params[strength]=float(np.clip(params[strength]*factor,1e-4,1e5))
                if mid=='camd_qim2024':params['epsilon']*=factor
                if mid=='interblock_dct2023':params['guard']*=factor
                if mid=='hess_nha2023':params['quantization_step']=max(params['quantization_step'],2*params['alpha']+.001)
            if mid=='interblock_dct2023' and not any(abs(r['dev_psnr']-target)<=TOLERANCE for r in cache.values()):
                # Guard controls the high-fidelity floor; use real adapter values,
                # never post-blend or change baseline equations.
                for d in (24.,32.,40.,48.):
                    for guard in (.05,.2,.45,.9,1.6):
                        r=measure({'delta':d,'guard':guard,'offset':.01})
                        if r['status']=='complete' and abs(r['dev_psnr']-target)<=.20:break
                    if any(abs(r['dev_psnr']-target)<=.20 for r in cache.values()):break
            # If the warm start was poor, restart from the closest measured
            # point. For interblock, independent guard refinement can cross
            # the target when jointly scaling delta and guard stalls.
            if not any(abs(r['dev_psnr']-target)<=TOLERANCE for r in cache.values()):
                start_row=min(cache.values(),key=lambda r:abs(r['dev_psnr']-target));params=dict(start_row['parameters'])
                for _ in range(4):
                    r=measure(params)
                    if r['status']!='complete' or abs(r['dev_psnr']-target)<=.20:break
                    factor=float(np.clip(10**((r['dev_psnr']-target)/20),.5,2.));params=dict(params);params[strength]=float(np.clip(params[strength]*factor,1e-4,1e5))
                    if mid=='camd_qim2024':params['epsilon']*=factor
                    if mid=='interblock_dct2023':params['guard']*=factor
                    if mid=='hess_nha2023':params['quantization_step']=max(params['quantization_step'],2*params['alpha']+.001)
                if mid=='interblock_dct2023' and not any(abs(r['dev_psnr']-target)<=TOLERANCE for r in cache.values()):
                    near=min(cache.values(),key=lambda r:abs(r['dev_psnr']-target));p0=near['parameters'];d=float(p0['delta']);g=float(p0['guard'])
                    for f in (.8,1.2,.6,1.4,.4,1.6):
                        r=measure({**p0,'guard':float(np.clip(g*f,.0001,.499*d))})
                        if r['status']=='complete' and abs(r['dev_psnr']-target)<=.20:break
            ranked=list(cache.values());supported=[r for r in ranked if abs(r['dev_psnr']-target)<=TOLERANCE]
            row=min(supported,key=lambda r:(r['dev_clean_ber'],abs(r['dev_psnr']-target))) if supported else min(ranked,key=lambda r:abs(r['dev_psnr']-target))
            ok=abs(row['dev_psnr']-target)<=TOLERANCE
            choices[str(target)][mid]={'parameters':row['parameters'],'dev_psnr':row['dev_psnr'],'dev_min_psnr':row['dev_min_psnr'],'dev_clean_ber':row['dev_clean_ber'],'selection_policy':'development_mean_psnr_interval; prefer clean recovery within interval; no execution gate','supported_on_development':bool(ok),'quality_supported':bool(ok),'clean_recovery_supported':bool(row['dev_clean_ber']<=.001)}
        if checkpoint is not None and all(mid in v for v in choices.values()):
            atomic_json(checkpoint,{'records':records[offset:],'choices':{db:v[mid] for db,v in choices.items()}})
        print('Calibrated:',mid,choices[str(MAIN_TARGET)].get(mid),flush=True)
    if len(choices[str(MAIN_TARGET)])!=len(FAST_METHODS)-1: raise RuntimeError('At least one baseline failed every calibration configuration; see baseline calibration diagnostics')
    return choices,records
