"""Independent checks of metrics from stored public benchmark predictions. NumPy 2.5.3."""
import numpy as np

def ap(y,p):
    values,group,count = np.unique(p,return_inverse=True,return_counts=True)
    pos = np.bincount(group.ravel(),weights=y.ravel(),minlength=len(values))[::-1]
    if not pos.sum():
        return np.nan
    return np.dot(pos, pos.cumsum()/count[::-1].cumsum())/pos.sum()

def colap(y,p):
    return np.asarray([ap(y[:,i],p[:,i]) for i in range(y.shape[1])])

def midrank(x):
    vals,idx,n = np.unique(x,return_inverse=True,return_counts=True)
    return (n.cumsum()-(n-1)/2)[idx]

def auc_risk(e,u,curve=False):
    rank = midrank(u)
    positive = np.count_nonzero(e)
    negative = len(e)-positive
    auc = (rank[e].sum()-positive*(positive+1)/2)/(positive*negative) if positive*negative else np.nan
    keys,idx,n = np.unique(u,return_inverse=True,return_counts=True)
    errs = np.bincount(idx,weights=e,minlength=len(keys))
    k = np.arange(1,len(e)+1)
    prior_n = np.repeat(n.cumsum()-n,n)
    prior_err = np.repeat(errs.cumsum()-errs,n)
    risk = (prior_err+(k-prior_n)*np.repeat(errs/n,n))/k
    if curve: return risk
    return auc, np.trapezoid(risk,k/len(k))

def binary_h(x):
    p=x.astype(float)
    z=np.zeros_like(p)
    inside=(p>0)&(p<1)
    q=p[inside]
    z[inside]=-(q*np.log(q)+(1-q)*np.log1p(-q))
    return z

def ece(y,p):
    q=p.astype(float)
    ranks=np.argsort(q)
    boundaries=np.linspace(0,len(q),16,dtype=int)
    return sum(abs((y[ix].astype(float)-q[ix]).sum()) for ix in np.split(ranks,boundaries[1:-1]))/len(q)
