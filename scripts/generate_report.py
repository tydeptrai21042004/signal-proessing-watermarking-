#!/usr/bin/env python3
"""Generate figures directly from measured cases, never from placeholder values."""
import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

def main():
    p=argparse.ArgumentParser(); p.add_argument('output',nargs='?',default='benchmark_results'); args=p.parse_args(); root=Path(args.output); fig=root/'figures'; fig.mkdir(exist_ok=True)
    allrows=pd.read_csv(root/'all_cases.csv'); df=allrows[allrows.status=='complete'];
    if 'family' in df:
        df.groupby(['method','access','track','family'])[['ber','nc','ncc','clean_psnr','recovery']].mean().reset_index().to_csv(root/'family_summary.csv',index=False)
    if 'calibration_seen' in df:
        df[df.track.isin(['normal','operational'])].groupby(['method','track','calibration_seen']).agg(mean_ber=('ber','mean'),mean_nc=('nc','mean'),mean_ncc=('ncc','mean'),count=('ber','size')).reset_index().to_csv(root/'generalization_summary.csv',index=False)
    for track in ['normal','operational']:
        g=df[df.track==track]
        if g.empty: continue
        mat=g.pivot_table(index='method',columns='case',values='ber'); f,ax=plt.subplots(figsize=(max(8,len(mat.columns)*.22),max(3,len(mat)*.45))); im=ax.imshow(mat,aspect='auto',vmin=0,vmax=.5,cmap='viridis_r'); ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=90); ax.set_yticks(range(len(mat.index)),mat.index); f.colorbar(im,ax=ax,label='Mean BER'); f.tight_layout(); f.savefig(fig/f'{track}_heatmap.pdf'); plt.close(f)
        f,ax=plt.subplots(); mean=g.groupby('method')[['clean_psnr','ber']].mean()
        for mid,r in mean.iterrows(): ax.scatter(r.clean_psnr,r.ber); ax.annotate(mid,(r.clean_psnr,r.ber),fontsize=7)
        ax.set(xlabel='Clean PSNR (dB)',ylabel='Mean BER'); f.tight_layout(); f.savefig(fig/f'{track}_pareto.pdf'); plt.close(f)
    for track in ['normal','operational']:
        g=df[df.track==track]
        if g.empty: continue
        mean=g.groupby('method')[['clean_psnr','nc']].mean().sort_values('nc',ascending=False)
        f,ax=plt.subplots(figsize=(8,4)); ax.barh(mean.index[::-1],mean.nc[::-1]); ax.set(xlabel='Mean NC',xlim=(0,1)); f.tight_layout(); f.savefig(fig/f'{track}_nc.pdf'); plt.close(f)
        f,ax=plt.subplots()
        for mid,r in mean.iterrows(): ax.scatter(r.clean_psnr,r.nc); ax.annotate(mid,(r.clean_psnr,r.nc),fontsize=7)
        ax.set(xlabel='Clean PSNR (dB)',ylabel='Mean NC'); f.tight_layout(); f.savefig(fig/f'{track}_nc_pareto.pdf'); plt.close(f)
    if 'ber_bound' in df:
        g=df.dropna(subset=['ber_bound']); f,ax=plt.subplots(); ax.scatter(g.ber_bound,g.ber,s=5,alpha=.3); ax.plot([0,1],[0,1],'--'); ax.set(xlabel='Sufficient BER upper bound',ylabel='Observed BER'); f.tight_layout(); f.savefig(fig/'bound.pdf'); plt.close(f)
    # Compare actual continuous margin CDFs on identical clean ablation cases.
    ablation=root/'ablation'/'all_cases.csv'
    if ablation.exists():
        a=pd.read_csv(ablation); cols=[f'vulnerable_{i:02d}' for i in range(1,11)]
        if set(cols).issubset(a.columns):
            a=a[(a.status=='complete')&(a.track=='clean')].dropna(subset=cols)
            if not a.empty:
                curves=a.groupby('method')[cols].mean()
                curves.to_csv(root/'margin_vulnerability.csv')
                f,ax=plt.subplots()
                for mid,r in curves.iterrows(): ax.step(np.r_[0,np.arange(1,11)/10],np.r_[0,r.to_numpy(float)],where='post',label=mid)
                ax.set(xlabel='Normalized perturbation radius',ylabel='Certified vulnerable fraction',ylim=(0,1)); ax.legend(fontsize=8); f.tight_layout(); f.savefig(fig/'margin_vulnerability.pdf'); plt.close(f)
    tests=[]
    rng=np.random.default_rng(42)
    for track,g in df.groupby('track'):
        mat=g.pivot_table(index=['host','payload','case'],columns='method',values='ber')
        if 'proposal' not in mat: continue
        for mid in mat.columns:
            if mid=='proposal': continue
            pair=mat[['proposal',mid]].dropna(); diff=(pair['proposal']-pair[mid]).groupby('host').mean();
            if len(diff):
                boot=rng.choice(diff.to_numpy(),(2000,len(diff)),replace=True).mean(axis=1)
                tests.append({'access':g[g.method==mid].access.iloc[0],'track':track,'baseline':mid,'hosts':len(diff),'paired_cases':len(pair),'mean_paired_ber_difference':diff.mean(),'ci_low':np.quantile(boot,.025),'ci_high':np.quantile(boot,.975),'wilcoxon_p':wilcoxon(diff).pvalue if np.any(diff!=0) else 1.})
    pd.DataFrame(tests).to_csv(root/'paired_tests.csv',index=False)
    negpath=root/'negative_scores.csv'
    if negpath.exists():
        from sklearn.metrics import roc_curve
        try: neg=pd.read_csv(negpath)
        except pd.errors.EmptyDataError: neg=pd.DataFrame()
        f,ax=plt.subplots(); count=0
        if 'score' in neg:
            for mid,g in neg[(neg.status=='complete')&(neg.split=='negative_test')&(neg.track=='clean')&(neg.reference=='logo1')].groupby('method'):
                pos=df[(df.method==mid)&(df.track=='clean')&(df.payload=='logo1')].bit_accuracy
                if len(pos) and len(g):
                    y=np.r_[np.zeros(len(g)),np.ones(len(pos))]; scores=np.r_[g.score,pos]; x,z,_=roc_curve(y,scores); ax.plot(x,z,label=mid); count+=1
        if count: ax.legend(); ax.set(xlabel='False-positive rate',ylabel='True-positive rate'); f.tight_layout(); f.savefig(fig/'roc_clean.pdf')
        plt.close(f)
    matched=root/'distortion_matched.csv'
    if matched.exists():
        tab=pd.read_csv(matched)
        for track in ('normal','operational'):
            g=tab[(tab.track==track)&tab.development_supported.astype(str).str.lower().eq('true')]; f,ax=plt.subplots()
            for mid,h in g.groupby('method'):
                h=h.sort_values('clean_psnr'); ax.plot(h.clean_psnr,h.ber,'o-',label=mid)
            ax.set(xlabel='Achieved clean PSNR (dB)',ylabel='Mean BER on matched subset'); ax.legend(fontsize=7); f.tight_layout(); f.savefig(fig/f'matched_{track}.pdf'); plt.close(f)
            f,ax=plt.subplots()
            for mid,h in g.groupby('method'):
                h=h.sort_values('clean_psnr');ax.plot(h.clean_psnr,h.nc,'o-',label=mid)
            ax.set(xlabel='Achieved test clean PSNR (dB)',ylabel='Mean NC');ax.legend(fontsize=7);f.tight_layout();f.savefig(fig/f'matched_{track}_nc.pdf');plt.close(f)
    sec=root/'security_summary.csv'
    if sec.exists():
        tab=pd.read_csv(sec); g=tab[(tab.method=='proposal')&(tab.track=='security')]
        if not g.empty:
            f,ax=plt.subplots(figsize=(8,4)); xx=np.arange(len(g)); ax.bar(xx-.18,g.accepted,width=.36,label='Original-message acceptance'); ax.bar(xx+.18,g.wrong_accepted,width=.36,label='Second-message acceptance'); ax.set_xticks(xx,g.task,rotation=30,ha='right'); ax.set_ylim(0,1); ax.legend(fontsize=8); f.tight_layout(); f.savefig(fig/'security.pdf'); plt.close(f)
    from watermark_pipeline.benchmark.reviewer_experiments import reviewer_analysis
    reviewer_analysis(root,allrows)
    from watermark_pipeline.benchmark.reviewer import evidence_map
    evidence_map(root)
if __name__=='__main__':main()
