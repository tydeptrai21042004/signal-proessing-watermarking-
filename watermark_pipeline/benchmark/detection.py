"""Empirical thresholds; strict greater-than comparison handles score ties."""
import numpy as np
from scipy.stats import beta
from sklearn.metrics import roc_auc_score,average_precision_score,roc_curve

def calibrate_threshold(scores,alpha):
    s=np.sort(np.asarray(scores,float)); n=len(s)
    if not n: raise ValueError('No negative calibration scores')
    # Finite-sample split-conformal order statistic; +inf when target unsupported.
    k=int(np.ceil((n+1)*(1-alpha)))
    return float(s[k-1]) if k<=n else float('inf')

def evaluate(negative_cal,negative_test,positive,alpha):
    neg=np.asarray(negative_test,float); pos=np.asarray(positive,float); t=calibrate_threshold(negative_cal,alpha)
    if not len(neg) or not len(pos): raise ValueError('Both held-out classes required')
    fp=int(np.sum(neg>t)); n=len(neg)
    # Binomial interval only applicable to independent host-level negative scores.
    lo=0. if fp==0 else float(beta.ppf(.025,fp,n-fp+1)); hi=1. if fp==n else float(beta.ppf(.975,fp+1,n-fp))
    tp=int(np.sum(pos>t)); np_=len(pos)
    tlo=0. if tp==0 else float(beta.ppf(.025,tp,np_-tp+1)); thi=1. if tp==np_ else float(beta.ppf(.975,tp+1,np_-tp))
    y=np.r_[np.zeros(n),np.ones(len(pos))]; score=np.r_[neg,pos]; fpr,tpr,_=roc_curve(y,score); k=int(np.argmin(abs(fpr-(1-tpr))))
    return {'target_fpr':alpha,'threshold':t,'calibration_n':len(negative_cal),'negative_n':n,'positive_n':len(pos),'observed_fpr':fp/n,'fpr_ci_low':lo,'fpr_ci_high':hi,'tpr':float(np.mean(pos>t)),'tpr_ci_low':tlo,'tpr_ci_high':thi,'false_positives':fp,'true_positives':tp,'roc_auc':float(roc_auc_score(y,score)),'pr_auc':float(average_precision_score(y,score)),'eer_approx':float((fpr[k]+1-tpr[k])/2),'target_resolvable':bool(np.isfinite(t)),'ci_upper_below_target':hi<=alpha}


def identify(scores, threshold, gap_threshold=0.0):
    """Closed-set identity with rejection, independent of the true message."""
    scores=np.asarray(scores,float)
    if scores.ndim!=1 or len(scores)<2 or not np.all(np.isfinite(scores)):
        raise ValueError('Expected finite scores for at least two references')
    best=int(np.argmax(scores)); second=float(np.max(np.delete(scores,best)))
    return best if scores[best]>threshold and scores[best]-second>gap_threshold else None
