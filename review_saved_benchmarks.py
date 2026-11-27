import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name] = '1'
import csv
import hashlib
import itertools
import json
import platform
from pathlib import Path
import numpy as np

import argparse
parser = argparse.ArgumentParser(description="Recalculate the archived public benchmark comparisons from saved predictions.")
parser.add_argument("--archive", required=True, type=Path, help="Directory containing data/splits and results.")
parser.add_argument("--reference", required=True, type=Path, help="Directory containing correction tables and public reference summaries.")
parser.add_argument("--output", required=True, type=Path, help="New directory for computed results.")
args = parser.parse_args()
ROOT = args.archive.resolve()
COR = args.reference.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=False)
hashes = {}
def record(path):
    if str(path) not in hashes:
        with path.open('rb') as f:
            hashes[str(path)] = hashlib.file_digest(f,'sha256').hexdigest()
    return path
def read_json(p):
    return json.loads(record(p).read_text(encoding='utf-8-sig'))
def rows(path):
    with record(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def write_csv(name, data):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)

def ranks(x):
    _, inv, counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inv]
def rho(a,b):
    x,y=ranks(a),ranks(b)
    x-=x.mean()
    y-=y.mean()
    return (x@y)/np.sqrt((x@x)*(y@y))
def weights(order,names):
    idx={name:i for i,name in enumerate(names)}
    return np.array([np.bincount([idx[v] for v in r.split('|')],minlength=len(names)) for r in order],dtype=float)
def ap_draws(parts, w):
    # All distinct scores of positive frames are recall jumps. At each jump count ALL
    # frames with score >= threshold, including negatives tied at that value.
    hits=[np.sort(p[y.astype(bool)]) for y,p in parts]
    thresh=np.unique(np.concatenate(hits))[::-1]
    out=np.full(len(w),np.nan)
    if not len(thresh): return out
    at=np.array([np.searchsorted(a,thresh,'right')-np.searchsorted(a,thresh,'left') for a in hits],float)
    above=np.array([len(p)-np.searchsorted(np.sort(p),thresh,'left') for y,p in parts],float)
    for start in range(0,len(w),128):
        sl=slice(start,start+128)
        pos=w[sl]@at
        total=w[sl]@above
        n=pos.sum(axis=1)
        precision=np.divide(pos.cumsum(axis=1),total,out=np.zeros_like(total),where=total>0)
        out[sl]=np.divide((pos*precision).sum(axis=1),n,out=np.full(len(n),np.nan),where=n>0)
    return out
def aps(y,p,vid,w):
    groups=[(y[vid==n],p[vid==n]) for n in np.unique(vid)]
    macro=np.stack([ap_draws([(a[:,j],b[:,j]) for a,b in groups],w) for j in range(y.shape[1])],axis=1)
    return macro
def micro(y,p,v,w):
    parts=[(y[v==s].ravel(),p[v==s].ravel()) for s in np.unique(v)]
    return ap_draws(parts,w)
def strata(counts):
    ids=np.flatnonzero(counts)
    ordered=ids[np.lexsort((ids,-counts[ids]))]
    return np.split(ordered,[len(ids)//3,2*len(ids)//3])
def retention(y,p,b,v,w,groups):
    unique,inv=np.unique(w,axis=0,return_inverse=True)
    ai,ab=aps(y,p,v,unique),aps(y,b,v,unique)
    result=[]
    for group in groups:
        base=np.nansum(ai[:,group],axis=1)
        result.append(np.divide(100*np.nansum(ab[:,group],axis=1),base,out=np.full(len(base),np.nan),where=base>0))
    return np.stack(result,axis=1)[inv]
def uncertainties(p):
    # Symmetric binary entropy, float64, h(0)=h(1)=0. Use the frozen mathematical
    # expression for p and 1-p to preserve the original floating-point tie blocks.
    e=[]
    for block in np.array_split(p,32):
        q=block.astype(float)
        h=np.zeros_like(q)
        inner=(q>0)&(q<1)
        a=q[inner]
        h[inner]=-a*np.log(a)-(1-a)*np.log1p(-a)
        e.extend(h.max(axis=1))
    return 1.-p.max(axis=1).astype(float),np.array(e)
def discrimination(err,u,v,w):
    names=np.unique(v)
    _,inv=np.unique(u,return_inverse=True)
    bins=inv.max()+1
    count=np.stack([np.bincount(inv[v==s],minlength=bins) for s in names]).astype(float)
    fail=np.stack([np.bincount(inv[(v==s)&err],minlength=bins) for s in names]).astype(float)
    maximum=int((w@count.sum(axis=1)).max())
    harmonic=np.r_[0.,np.cumsum(1/np.arange(1,maximum+1,dtype=np.longdouble),dtype=np.longdouble)].astype(float)
    auc,aurc=[],[]
    for weight in w:
        n=weight@count
        e=weight@fail
        keep=n>0
        n,e=n[keep],e[keep]
        neg=n-e
        auc.append(np.dot(e,neg.cumsum()-.5*neg)/(e.sum()*neg.sum()))
        # Sum the expected risks over all positions in each equal-score block.
        end=n.cumsum().astype(int)
        start=end-n.astype(int)
        q=e/n
        before=e.cumsum()-e
        risk_sum=(e+(before-q*start)*(harmonic[end]-harmonic[start])).sum()
        aurc.append((risk_sum-.5*(q[0]+e.sum()/end[-1]))/end[-1])
    return np.array(auc),np.array(aurc)
def gap(y,p,v,w):
    sums,counts=[],[]
    for s in np.unique(v):
        a,b=y[v==s],p[v==s]
        mask=b>=.5
        sums.append((b[mask].astype(float)-a[mask]).sum())
        counts.append(mask.sum())
    return (w@np.asarray(sums))/(w@np.asarray(counts))

def ece(y,p):
    q=p.astype(float)
    ordered=np.argsort(q)
    edges=np.linspace(0,len(q),16,dtype=int)
    return sum(abs((y[group]-q[group]).sum()) for group in np.split(ordered,edges[1:-1]))/len(q)

def audit_schedules(system,fold_data,classes,class_rng):
    checked=[]
    def add(stage,actual,expected):
        checked.append((stage,actual!='|'.join(str(i) for i in expected)))
    for r in matching('P1',system):
        add('P1 class',r['class_draw_order'],class_rng.choice(classes,classes,replace=True))
    rng=np.random.default_rng(20260913)
    folds={f:(np.unique(d[3]),matching('P2',system,f)) for f,d in fold_data.items()}
    for i in range(1000):
        for names,rr in folds.values():
            add('P2 fold-procedure',rr[i]['procedure_draw_order'],rng.choice(names,len(names),replace=True))
    rng=np.random.default_rng(20260912)
    names=np.unique(np.concatenate([d[3] for d in fold_data.values()]))
    for r in matching('P4',system):
        add('P4 procedure',r['procedure_draw_order'],rng.choice(names,len(names),replace=True))
    for stage in dict.fromkeys(s for s,_ in checked):
        flags=[diff for s,diff in checked if s==stage]
        schedule_checks.append(dict(system=system,stage=stage,schedule_rows=len(flags),ordered_sequence_mismatches=sum(flags)))

ref=read_json(COR/'benchmark_reference.json')
subdirs={'P1':'02_P1','P2':'03_P2','P4':'01_P4_v2'}
schedule={k:rows(COR/d/'bootstrap_draws.csv') for k,d in subdirs.items()}
stored={k:{(r['system'],int(r['draw'])):r for r in rows(COR/d/'bootstrap_values.csv')} for k,d in subdirs.items()}
p2class=rows(COR/'03_P2/fold_class_old_new.csv')
n4rows=rows(COR/'04_P3/all_cohort_draws.csv')
historic=rows(COR/'historical_multiseed_by_condition.csv')
draws=[]
intervals=[]
seed_table=[]
fold_checks=[]
schedule_checks=[]
curve_checks=[]
curve_reference={(r['system'],int(r['N'])):r for r in rows(COR/'04_P3/cohort_curve_summary.csv')}
class_rng=np.random.default_rng(20260912)
tol=1e-9
def compare(system,stage,cols):
    for metric,arr in cols.items():
        archived=np.array([float(stored[stage][system,i][metric]) for i in range(len(arr))])
        assert np.isfinite(arr).all() and np.isfinite(archived).all()
        target=ref[stage][system]['CI' if stage=='P1' else 'new_CI'][metric]
        lo,hi=np.percentile(arr,[2.5,97.5])
        delta=np.abs(arr-archived)
        intervals.append(dict(system=system,stage=stage,metric=metric,independent_draws=len(arr),low=lo,high=hi,locked_low=target[0],locked_high=target[1],max_draw_abs_diff=delta.max(),draws_outside_tolerance=int((delta>tol).sum()),tolerance=tol,interval_pass=bool(max(abs(lo-target[0]),abs(hi-target[1]))<=tol)))
        for i,val in enumerate(arr):
            draws.append(dict(system=system,stage=stage,cohort_N='',draw=i,metric=metric,independent=val,archived=archived[i],abs_difference=delta[i]))
def matching(stage,system,fold=None):
    rr=[r for r in schedule[stage] if r['system']==system and (fold is None or int(r['fold'])==fold)]
    rr.sort(key=lambda r:int(r['draw']))
    assert [int(r['draw']) for r in rr]==list(range({'P1':10000,'P2':1000,'P4':500}[stage]))
    return rr
configs=[('ResNet-ProstaTD','layer1/resnet50','gaussian_blur_moderate'),('Swin-ProstaTD','layer1/swin_t','gaussian_blur_moderate'),('ResNet-CholecT50','layer1_cholect50','blur')]
for system,rel,cond in configs:
    chole='Cholec' in system
    splits=read_json(ROOT/'data/splits'/('cholect50_cv.json' if chole else 'official_folds.json'))
    if not chole: splits=splits['folds']
    for seed in (range(3) if rel=='layer1/resnet50' else [0]):
        print(system,seed,flush=True)
        fold_data={}
        for fold in (range(5) if chole else range(1,6)):
            path=ROOT/'results'/rel/f'fold{fold}'/f'seed{seed}'/'eval'
            with np.load(record(path/'scores_id.npz')) as a,np.load(record(path/f'scores_{cond}.npz')) as b:
                assert all(np.array_equal(a[k],b[k]) for k in ('video_id','frame_id','y'))
                v=a['video_id'].astype(str)
                assert set(v)==set(splits[str(fold)]['test'])
                fold_data[fold]=(a['y'],a['p'].astype('f'),b['p'].astype('f'),v)
        y,p,b,v=[np.concatenate([data[k] for data in fold_data.values()]) for k in range(4)]
        names=np.unique(v)
        if seed==0: audit_schedules(system,fold_data,y.shape[1],class_rng)
        counts={s:y[v==s].sum(axis=0,dtype=np.int64) for s in names}
        ratios=[]
        for fold,(fy,fp,fb,fv) in fold_data.items():
            fcounts=sum(counts[s] for s in splits[str(fold)]['train'])
            oldfreq=sorted((r for r in p2class if r['system']==system and int(r['fold'])==fold),key=lambda r:int(r['class_id']))
            assert np.array_equal(fcounts,[int(r['binary_frame_frequency']) for r in oldfreq])
            groups=strata(fcounts)
            for g,t in zip(groups,('Head','Mid','Tail')): assert all(oldfreq[j]['final_group']==t for j in g)
            w=np.ones((1,len(set(fv))))
            if seed==0: w=np.vstack([w,weights([r['procedure_draw_order'] for r in matching('P2',system,fold)],np.unique(fv))])
            ratios.append(retention(fy,fp,fb,fv,w,groups))
        ratios=np.array(ratios)
        hw=np.nanmean(ratios,axis=0)
        if seed==0:
            for j,k in enumerate(('Head','Mid','Tail')):
                counts_valid=np.isfinite(ratios[:,1:,j]).sum(axis=0)
                ndiff=sum(int(stored['P2'][system,i][k+'_valid_folds'])!=int(z) for i,z in enumerate(counts_valid))
                fold_checks.append(dict(system=system,group=k,valid_fold_count_disagreements=ndiff))
            compare(system,'P2',dict(Head=hw[1:,0],Mid=hw[1:,1],Tail=hw[1:,2],Head_minus_Tail=hw[1:,0]-hw[1:,2]))
        w=np.ones((1,len(names)))
        if seed==0:
            rr=matching('P4',system)
            w=np.vstack([w,weights([r['procedure_draw_order'] for r in rr],names)])
            assert np.array_equal(w[1:]@np.array([(v==s).sum() for s in names]),[int(r['frame_count']) for r in rr])
        u,h=uncertainties(p)
        err=np.any(y!=(p>=.5),axis=1)
        ua,ur=discrimination(err,u,v,w)
        ea,er=discrimination(err,h,v,w)
        pg=gap(y,p,v,w)
        if seed==0:
            compare(system,'P4',dict(maxp_AUROC=ua[1:],entropy_AUROC=ea[1:],paired_AUROC_difference=(ea-ua)[1:],maxp_AURC=ur[1:],entropy_AURC=er[1:],gap=pg[1:]))
        pc=aps(y,p,v,w[:1])[0]
        freq=y.sum(axis=0)
        assert np.isfinite(pc).all()
        if seed==0:
            cid=[np.fromstring(r['class_draw_order'],dtype=int,sep='|') for r in matching('P1',system)]
            compare(system,'P1',{'new_AP_average_rank_rho':np.array([rho(freq[c],pc[c]) for c in cid])})
        full_micro=micro(y,p,v,w[:1])[0]
        row=dict(system=system,seed=seed,historical_fold_mean_id='',pooled_macro_AP=pc.mean(),pooled_micro_AP=full_micro,pooled_rho=rho(freq,pc),Head_retention=hw[0,0],Mid_retention=hw[0,1],Tail_retention=hw[0,2],Head_minus_Tail=hw[0,0]-hw[0,2],positive_gap=pg[0],maxp_AUROC=ua[0],entropy_AUROC=ea[0],paired_AUROC_difference=ea[0]-ua[0],maxp_AURC=ur[0],entropy_AURC=er[0],N4_cohorts='',N4_macro_mean='',N4_macro_SD='',N4_micro_mean='',N4_micro_SD='')
        for label,prediction in [('id',p),('blur',b)]:
            mask=prediction>=.5
            row['macro_ece_'+label]=np.mean([ece(y[:,i],prediction[:,i]) for i in range(y.shape[1])])
            row['positive_ece_'+label]=ece(y[mask],prediction[mask])
            if seed==0:
                for key in ('macro_ece_','positive_ece_'):
                    assert abs(row[key+label]-ref['descriptive'][system][key+label])<tol
        if system=='ResNet-ProstaTD':
            row['historical_fold_mean_id']=next(r for r in historic if r['condition']=='id')['seed'+str(seed)]
        gr=[r for r in n4rows if r['system']==system and (seed==0 or r['N']=='4')]
        nw=weights([r['procedure_ids'] for r in gr],names)
        ns=np.array([int(r['N']) for r in gr])
        assert np.array_equal(nw.sum(axis=1),ns) and nw.max()==1
        if not chole: assert len(np.unique(nw[ns==4],axis=0))==5985
        classes=aps(y,p,v,nw)
        valid=np.isfinite(classes).sum(axis=1)
        macro_all=np.nanmean(classes,axis=1)
        micro_all=micro(y,p,v,nw)
        macro4,micro4=macro_all[ns==4],micro_all[ns==4]
        row.update(N4_cohorts=len(macro4),N4_macro_mean=macro4.mean(),N4_macro_SD=macro4.std(),N4_micro_mean=micro4.mean(),N4_micro_SD=micro4.std())
        if seed==0:
            assert np.array_equal(valid,[int(r['valid_classes']) for r in gr])
            for col,arr in [('macro_AP',macro_all),('micro_AP',micro_all)]:
                for r,val in zip(gr,arr):
                    original=float(r[col])
                    draws.append(dict(system=system,stage='P3',cohort_N=r['N'],draw=r['draw'],metric=col,independent=val,archived=original,abs_difference=abs(original-val)))
            for n in sorted(set(ns)):
                ma,mi=macro_all[ns==n],micro_all[ns==n]
                lo,hi=np.percentile(ma,[2.5,97.5])
                stats=dict(macro_mean=ma.mean(),macro_SD=ma.std(),macro_empirical_low=lo,macro_empirical_high=hi,micro_mean=mi.mean(),micro_SD=mi.std(),RelSD=ma.std()/pc.mean())
                for key,val in stats.items():
                    orig=float(curve_reference[system,n][key])
                    curve_checks.append(dict(system=system,N=n,cohorts=len(ma),metric=key,independent=val,archived=orig,abs_difference=abs(val-orig)))
        seed_table.append(row)
        write_csv('seed_stability.csv',seed_table)
        write_csv('intervals.csv',intervals)
        write_csv('bootstrap_and_cohort_values.csv',draws)
        print('finished',system,seed,flush=True)
write_csv('valid_fold_counts.csv',fold_checks)
write_csv('schedule_verification.csv',schedule_checks)
write_csv('cohort_curve_verification.csv',curve_checks)
summary=dict(python=platform.python_version(),numpy=np.__version__,tolerance=tol,inputs=hashes,draw_statistics=len(draws),max_abs_difference=max(r['abs_difference'] for r in draws),draw_statistics_outside_tolerance=sum(int(r['abs_difference']>tol) for r in draws),ci_endpoints_outside_tolerance=sum(int(abs(r[k]-r['locked_'+k])>tol) for r in intervals for k in ['low','high']),fold_count_disagreements=sum(r['valid_fold_count_disagreements'] for r in fold_checks),schedule_mismatches=sum(r['ordered_sequence_mismatches'] for r in schedule_checks),curve_summary_max_abs_diff=max(r['abs_difference'] for r in curve_checks))
(OUT/'run_receipt.json').write_text(json.dumps(summary,indent=2,default=float),encoding='utf-8')

