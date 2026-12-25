"""Deterministic metrics from recorded predictions. Does not import any trained model."""
from __future__ import annotations
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from src.common import REGISTRY,safe_child,sha

def div(a,b):
    return float(a/b) if b else None

def mean_defined(xs):
    seq=[x for x in xs if x is not None]
    return float(np.mean(seq)) if seq else None

def rectangles_iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0.,x2-x1)*max(0.,y2-y1)
    return float(inter/max(1e-12,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter))

def prf(tp,fp,fn):
    return {'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn),
            'tp':int(tp),'fp':int(fp),'fn':int(fn)}

def rank_metrics(y,score):
    y=np.asarray(y,dtype=bool)
    score=np.asarray(score,dtype=np.float64)
    if len(y)!=len(score) or not np.isfinite(score).all():raise ValueError('invalid ranking inputs')
    if not len(y) or not y.any() or y.all():return {'auroc':None,'auprc':None}
    order=np.argsort(-score,kind='stable')
    y=y[order];s=score[order]
    end=np.flatnonzero(np.r_[s[:-1]!=s[1:],True])
    tp=np.cumsum(y)[end]
    fp=(end+1)-tp
    recall=np.r_[0.,tp/tp[-1]]
    fpr=np.r_[0.,fp/fp[-1]]
    p=tp/(end+1)
    return {'auroc':float(np.trapezoid(recall,fpr)),'auprc':float(np.sum(p*np.diff(recall)))}

def binary(rows,positive):
    flags=np.array([r['ground_truth']['label']==positive for r in rows],bool)
    scores=[r['prediction']['score'] for r in rows]
    pred=np.array([r['prediction']['label']==positive for r in rows],bool)
    tn=int((~flags&~pred).sum())
    stats=prf(int((flags&pred).sum()),int((~flags&pred).sum()),int((flags&~pred).sum()))
    stats.update(rank_metrics(flags,scores))
    stats.update(accuracy=div(stats['tp']+tn,len(rows)),tn=tn,n=len(rows),positive=positive,
                 fpr=div(stats['fp'],tn+stats['fp']),fnr=div(stats['fn'],stats['tp']+stats['fn']))
    return stats

def match_one(row,all_boxes=False):
    gt=row['ground_truth']['boxes']
    out=row['prediction']
    threshold=0. if all_boxes else out['threshold']
    available=set(range(len(gt)))
    events=[]
    preds=sorted(enumerate(out['boxes']),key=lambda z:-z[1]['confidence'])
    for i,b in preds:
        if b['confidence']<threshold:continue
        pairs=[(rectangles_iou(b['bbox'],g['bbox']),j) for j,g in enumerate(gt)]
        best,j=max(pairs,default=(0.,None))
        correct=[(v,k) for v,k in pairs if k in available and gt[k]['class']==b['class']]
        ov,target=max(correct,default=(0.,None))
        if ov>=.5:
            available.remove(target)
            status='tp'
        elif best>=.5 and gt[j]['class']!=b['class']:status='confusion'
        elif best>=.5:status='duplicate'
        elif best>0:status='misaligned'
        else:status='background'
        events.append(dict(pred_index=i,status=status,confidence=b['confidence'],**{'class':b['class']},
            matched_gt=target if status=='tp' else None,iou=round(ov,6) if status=='tp' else round(best,6),
            nearest_gt=j,nearest_iou=round(best,6)))
    return events,sorted(available)

def detection_details(row):
    events,miss=match_one(row)
    tp=sum(b['status']=='tp' for b in events)
    problems=[]
    if any(b['status']=='confusion' for b in events):problems.append('类别混淆')
    if len(events)>tp:problems.append('误检')
    if miss:problems.append('漏检')
    gt=row['ground_truth']['boxes']
    missing=[]
    for j in miss:
        b=gt[j]
        near=[(rectangles_iou(b['bbox'],p['bbox']),i,p['confidence']) for i,p in
              enumerate(row['prediction']['boxes']) if p['class']==b['class']]
        iou,i,conf=max(near,default=(0.,None,None))
        missing.append(dict(gt_index=j,nearest_same_class=i,iou=round(iou,6),confidence=conf))
    return dict(matches=events,unmatched_gt=miss,miss_detail=missing,
                problems=problems,**prf(tp,len(events)-tp,len(miss)))

def average_precision(events,total):
    # All-points interpolation of the monotone precision envelope. Ties grouped.
    if not total:return None
    if not events:return 0.
    scores,hits=(np.asarray(t) for t in zip(*sorted(events,key=lambda e:-e[0])))
    end=np.flatnonzero(np.r_[scores[:-1]!=scores[1:],True])
    tp=np.cumsum(hits)[end]
    recall=np.r_[0.,tp/total]
    precision=tp/(end+1)
    return float(np.sum(np.diff(recall)*np.maximum.accumulate(precision[::-1])[::-1]))

def detection(rows):
    inventory=Counter()
    candidates=defaultdict(list)
    summary=defaultdict(Counter)
    sizes=defaultdict(Counter)
    normal_fp=0
    for row in rows:
        gt=row['ground_truth']['boxes']
        inventory.update(b['class'] for b in gt)
        all_events,_=match_one(row,True)
        for ev in all_events:candidates[ev['class']].append((ev['confidence'],int(ev['status']=='tp')))
        events,miss=match_one(row)
        if not gt and events:normal_fp+=1
        for ev in events:summary[ev['class']]['tp' if ev['status']=='tp' else 'fp']+=1
        for j,b in enumerate(gt):
            x,y,u,v=b['bbox']
            if j in miss:summary[b['class']]['fn']+=1
            sizes['small' if (u-x)*(v-y)<1024 else 'other']['miss' if j in miss else 'hit']+=1
    classes={}
    totals=Counter()
    for k in REGISTRY['D01']['labels']:
        c=summary[k]
        classes[k]=dict(n_gt=inventory[k],ap50=average_precision(candidates[k],inventory[k]),
                        **prf(c['tp'],c['fp'],c['fn']))
        totals.update(c)
    sizes={k:dict(hit=c['hit'],miss=c['miss'],recall=div(c['hit'],c['hit']+c['miss'])) for k,c in sizes.items()}
    return dict(n=len(rows),map50=mean_defined(c['ap50'] for c in classes.values()),
                **prf(totals['tp'],totals['fp'],totals['fn']),per_class=classes,by_size=sizes,
                n_gt=sum(inventory.values()),normal_images=sum(not r['ground_truth']['boxes'] for r in rows),
                normal_with_fp=normal_fp,ap_method='all-points precision envelope, class-aware IoU>=0.5')

def components(mask):
    """Run-length, 8-connected components. Independent of OpenCV and SciPy."""
    parent=[]
    runs=[]
    prev=[]
    def find(k):
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    ys,xs=np.nonzero(np.diff(np.pad(mask.astype(np.int8),((0,0),(1,1))),axis=1))
    last_y=-2
    curr=[]
    for y,x1,x2 in zip(ys[::2],xs[::2],xs[1::2]):
        if last_y!=y:
            prev=curr if y==last_y+1 else []
            curr=[]
            last_y=y
        k=len(parent)
        parent.append(k)
        for a,b,j in prev:
            if a<=x2 and b>=x1:parent[find(j)]=find(k)
        curr.append((x1,x2,k))
        runs.append((y,x1,x2,k))
    labels=np.zeros(mask.shape,np.int32)
    ids={}
    for y,x1,x2,k in runs:
        root=find(k)
        labels[y,x1:x2]=ids.setdefault(root,len(ids)+1)
    return labels,len(ids)

def histogram_auc(pos,neg):
    if not pos.sum() or not neg.sum():return None
    return float(np.sum(pos*(np.cumsum(neg)-.5*neg))/(pos.sum()*neg.sum()))

def pro_auc(weights,neg,n_regions,limit=.3):
    if not n_regions or not neg.sum():return None
    x=np.r_[0.,np.cumsum(neg[::-1])/neg.sum()]
    y=np.r_[0.,np.cumsum(weights[::-1])/n_regions]
    i=int(np.searchsorted(x,limit,side='right'))
    if i<len(x):
        yn=y[i-1]+(y[i]-y[i-1])*(limit-x[i-1])/(x[i]-x[i-1])
        x=np.r_[x[:i],limit];y=np.r_[y[:i],yn]
    return float(np.clip(np.trapezoid(y,x)/limit,0.,1.))

def localization_details(heat,mask,tau,localization_iou):
    area=int(mask.sum())
    seg=heat>=tau
    inter=int((seg&mask).sum())
    union=int((seg|mask).sum())
    # Exact per-image AUROC via ranks in the original float grid.
    auc=rank_metrics(mask.ravel(),heat.ravel())['auroc'] if area else None
    return dict(gt_pixels=area,pred_pixels=int(seg.sum()),intersection=inter,union=union,
        mask_iou=div(inter,union),pixel_auroc=auc,coverage=div(inter,area),localization_iou=localization_iou)

def load_pixel(root,row):
    f=safe_child(root,row['artifacts']['maps'])
    if sha(f)!=row['artifacts']['maps_sha256']:raise ValueError('heatmap checksum mismatch')
    with np.load(f,allow_pickle=False) as bundle:
        return bundle['heat'],bundle['mask'].astype(bool)

def visual_anomaly(rows,root):
    # Equal weight to each product category for main metrics.
    by_category=defaultdict(list)
    for r in rows:by_category[r['ground_truth']['category']].append(r)
    groups={}
    for cat,rr in sorted(by_category.items()):
        image=binary(rr,'anomaly')
        bins=65536
        pos=np.zeros(bins,np.float64);neg=pos.copy();weights=pos.copy()
        regions=0
        for row in rr:
            heat,mask=load_pixel(root,row)
            if heat.shape!=mask.shape or heat.shape!=(224,224) or not np.isfinite(heat).all():raise ValueError('invalid heatmap')
            # Both half-features have L2 norm one; distances are bounded by 2*sqrt(2).
            q=np.minimum(bins-1,np.maximum(0,np.floor(heat*float(bins/3)))).astype(np.int32)
            neg+=np.bincount(q[~mask],minlength=bins)
            if mask.any():
                pos+=np.bincount(q[mask],minlength=bins)
                cc,n=components(mask)
                regions+=n
                idx=cc[mask]
                w=1./np.bincount(idx)[idx]
                weights+=np.bincount(q[mask],weights=w,minlength=bins)
        groups[cat]=dict(n=len(rr),image_auroc=image['auroc'],pixel_auroc=histogram_auc(pos,neg),
                         aupro=pro_auc(weights,neg,regions),regions=regions,
                         positive_pixels=int(pos.sum()),**{k:image[k] for k in ['tp','fp','fn','tn']})
    return dict(n=len(rows),by_category=groups,**{k:mean_defined(g[k] for g in groups.values())
                for k in ['image_auroc','pixel_auroc','aupro']},
                **{k:sum(g[k] for g in groups.values()) for k in ['tp','fp','fn','tn']},
                averaging='macro over evaluable categories',pixel_grid=[224,224],auc_bins=65536,pro_max_fpr=.30)

def audio(rows):
    overall=binary(rows,'abnormal')
    for field,name in [('condition','by_condition'),('unit','by_unit')]:
        groups=defaultdict(list)
        for r in rows:groups[r['ground_truth'][field]].append(r)
        overall[name]={k:binary(v,'abnormal') for k,v in sorted(groups.items())}
    cross=defaultdict(list)
    for r in rows:
        g=r['ground_truth']
        cross[g['unit']+' / '+g['condition']].append(r)
    overall['by_unit_condition']={k:binary(v,'abnormal') for k,v in sorted(cross.items())}
    return overall

def evaluate(ds,rows,root):
    if not rows:return {'n':0}
    if any(r['dataset_id']!=ds for r in rows):raise ValueError('mixed dataset metrics unsupported')
    if len(set(r['case_id'] for r in rows))!=len(rows):raise ValueError('duplicate prediction')
    if ds=='D01':return detection(rows)
    if ds=='D02':return visual_anomaly(rows,root)
    if ds=='D03':return binary(rows,'NG')
    return audio(rows)

def per_case(ds,row,heat=None,mask=None,loc_tau=.10):
    gt=row.get('ground_truth')
    if not gt:return {'problems':[],'evaluable':False}
    if ds=='D01':return detection_details(row)
    p=row['prediction']
    bad=gt['label']!=p['label']
    issues=[]
    details={}
    if ds=='D02':
        if bad:issues.append('异常漏检' if gt['label']=='anomaly' else '正常误报')
        d=localization_details(heat,mask,p['pixel_threshold'],loc_tau)
        details.update(d)
        if gt['label']=='anomaly' and not bad and (d['mask_iou'] or 0)<loc_tau:issues.append('定位不准')
    if ds=='D03' and bad:
        issues.append('NG 误判为 OK' if gt['label']=='NG' else 'OK 误判为 NG')
    if ds in ('D04','D05') and bad:issues.append('异常漏检' if gt['label']=='abnormal' else '正常误报')
    return dict(problems=issues,**details)
