"""Check complete method matching independently of algorithm fidelity."""
import pandas as pd
from .fast_runtime import FAST_METHODS

KEY=['host','payload','track','case','seed']
FINGERPRINTS=['host_pixel_sha256','watermark_sha256','attack_seed','payload_bits']

def audit_pairs(frame, methods=None, expected_pairs=None, tracks=('clean','normal','operational'), watermark_manifest=None):
    methods=list(FAST_METHODS if methods is None else methods)
    expected=set(methods)
    d=frame[frame.track.isin(tracks)].copy()
    required=set(KEY+['method','status'])
    if not required<=set(d.columns):raise ValueError('Missing columns: '+str(sorted(required-set(d.columns))))
    if d.empty: return {'rows':0,'identity_matched':False,'fingerprints_verified':False,'complete':False}
    dup=int(d.duplicated(KEY+['method']).sum())
    grouped=d.groupby(KEY,dropna=False)
    bad=int(sum(set(g.method)!=expected for _,g in grouped))
    expected_sizes={'clean':1,'normal':60,'operational':24}
    pairs=d[['host','payload','seed']].drop_duplicates()
    by_track=d.groupby(['host','payload','seed','method','track']).case.nunique()
    wrong_count=0
    for h,w,s in pairs.itertuples(index=False,name=None):
        for m in methods:
            for t in tracks: wrong_count+=int(by_track.get((h,w,s,m,t),0)!=expected_sizes[t])
    fps_available=all(k in d.columns for k in FINGERPRINTS)
    fps_bad=None
    if fps_available:
        fps_bad=int(sum((d[k].isna().sum()) for k in FINGERPRINTS))
        for _,g in grouped:
            fps_bad+=sum(int(g[k].nunique(dropna=False)!=1) for k in FINGERPRINTS)
        fps_bad+=int((d.payload_bits!=4096).sum())
        for col,keys in [('host_pixel_sha256',['host']),('watermark_sha256',['host','payload','seed']),('watermark_sha256',['payload','seed'])]:
            fps_bad+=int((d.groupby(keys)[col].nunique(dropna=False)!=1).sum())
        for col in ('host_pixel_sha256','watermark_sha256'):
            fps_bad+=int((~d[col].astype(str).str.fullmatch(r'[0-9a-f]{64}')).sum())
    if watermark_manifest is not None:
        expected_watermarks={r['id']:r['watermark_sha256'] for r in watermark_manifest}
        if set(expected_watermarks)!={'logo1','logo2'} or len(expected_watermarks)!=2:
            raise ValueError('Expected two original watermark manifest entries')
        if not fps_available: fps_bad=1
        else:
            fps_bad+=int((d.watermark_sha256!=d.payload.map(expected_watermarks)).sum())
            fps_bad+=sum(set(g.payload)!=set(expected_watermarks) for _,g in d.groupby(['host','seed']))
    complete=bool((d.status=='complete').all())
    pair_count_ok=expected_pairs is None or len(pairs)==expected_pairs
    identity=not dup and not bad and not wrong_count and pair_count_ok
    return dict(rows=len(d),host_payload_pairs=len(pairs),expected_methods=methods,tracks=list(tracks),case_identities=int(grouped.ngroups),duplicate_method_cases=dup,unmatched_identities=bad,incomplete_condition_groups=wrong_count,pair_count_ok=bool(pair_count_ok),failed_rows=int((d.status!='complete').sum()),identity_matched=bool(identity),fingerprint_columns_present=fps_available,fingerprint_mismatches=fps_bad,fingerprints_verified=bool(identity and fps_available and fps_bad==0),complete=bool(identity and complete),source_algorithm_fidelity_verified=False)
