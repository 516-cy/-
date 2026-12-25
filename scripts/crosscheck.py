"""Independent accuracy check for recorded metrics.

Use a separate Python environment with numpy, scipy, scikit-learn, Pillow.
This script does not import the production metric, model or data preparation modules.
It reads source masks and saved outputs. It also quantifies the effect of 16-bit binning.
"""
import argparse
from collections import defaultdict, Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.ndimage import label as label_connected
import sklearn
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, precision_score, recall_score, f1_score
import PIL
from PIL import Image


def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return json.load(stream)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')


def binary(rows, positive):
    y=np.array([v['ground_truth']['label']==positive for v in rows],int)
    score=np.array([v['prediction']['score'] for v in rows],dtype=np.float64)
    pred=(score>=np.array([v['prediction']['threshold'] for v in rows])).astype(int)
    recorded=np.array([v['prediction']['label']==positive for v in rows],int)
    if not np.array_equal(recorded,pred):
        raise ValueError('recorded binary decisions differ from thresholds')
    tn,fp,fn,tp=[int(v) for v in confusion_matrix(y,pred,labels=[0,1]).ravel()]
    both=len(set(y))==2
    return dict(n=len(y),tp=tp,tn=tn,fp=fp,fn=fn,
        precision=float(precision_score(y,pred)) if tp+fp else None,
        recall=float(recall_score(y,pred)) if tp+fn else None,
        f1=float(f1_score(y,pred)) if tp+fn+fp else None,
        accuracy=float(np.mean(y==pred)),fpr=fp/(tn+fp) if tn+fp else None,fnr=fn/(tp+fn) if tp+fn else None,
        auroc=float(roc_auc_score(y,score)) if both else None,auprc=float(average_precision_score(y,score)) if both else None)


def detection(rows):
    """Compute class-wise vectorized pairwise intersections then assign by descending score."""
    truth=Counter()
    positive=Counter()
    predicted=Counter()
    sizes=Counter()
    size_hits=Counter()
    samples=defaultdict(list)
    normal=fp_boards=0
    for r in rows:
        g=r['ground_truth']['boxes']
        p=r['prediction']
        if not g:
            normal+=1
            if any(b['confidence']>=p['threshold'] for b in p['boxes']):
                fp_boards+=1
        for cls in {b['class'] for b in g+p['boxes']}:
            ref=np.array([b['bbox'] for b in g if b['class']==cls],dtype=np.float64).reshape(-1,4)
            truth[cls]+=len(ref)
            groups=['small' if v<1024 else 'other' for v in (ref[:,2:]-ref[:,:2]).prod(axis=1)]
            sizes.update(groups)
            proposals=[b for b in p['boxes'] if b['class']==cls]
            if not proposals:
                continue
            conf=np.array([b['confidence'] for b in proposals])
            xy=np.array([b['bbox'] for b in proposals],dtype=np.float64)
            lo=np.maximum(xy[:,None,:2],ref[None,:,:2])
            hi=np.minimum(xy[:,None,2:],ref[None,:,2:])
            inter=np.maximum(0.,hi-lo).prod(axis=2)
            areas=(xy[:,2:]-xy[:,:2]).prod(axis=1)[:,None]+(ref[:,2:]-ref[:,:2]).prod(axis=1)[None,:]
            matrix=inter/(areas-inter)
            for idx in np.argsort(-conf,kind='mergesort'):
                ok=False
                if len(ref) and matrix[idx].max()>=.5:
                    target=len(ref)-1-int(matrix[idx,::-1].argmax())
                    matrix[:,target]=-1
                    ok=True
                samples[cls].append((float(conf[idx]),int(ok)))
                if conf[idx]>=p['threshold']:
                    positive[cls]+=int(ok)
                    if ok:size_hits[groups[target]]+=1
                    predicted[cls]+=1
    def counts(tp,p,gt):
        return dict(tp=tp,fp=p-tp,fn=gt-tp,n_gt=gt,precision=tp/p if p else None,
                    recall=tp/gt if gt else None,f1=2*tp/(p+gt) if p+gt else None)
    per={}
    for cls,total in sorted(truth.items()):
        events=defaultdict(lambda:[0,0])
        for score,hit in samples[cls]:
            events[score][0]+=hit
            events[score][1]+=1
        hits=sum(x[0] for x in events.values())
        count=len(samples[cls])
        envelope=area=0.
        for score in sorted(events):
            envelope=max(envelope,hits/count)
            area+=envelope*events[score][0]
            hits-=events[score][0]
            count-=events[score][1]
        per[cls]=dict(ap50=area/total if total else None,**counts(positive[cls],predicted[cls],total))
    by_size={k:dict(hit=size_hits[k],miss=n-size_hits[k],recall=size_hits[k]/n) for k,n in sizes.items()}
    return dict(n=len(rows),normal_images=normal,normal_with_fp=fp_boards,per_class=per,by_size=by_size,
                map50=float(np.mean([v['ap50'] for v in per.values() if v['ap50'] is not None])),
                **counts(sum(positive.values()),sum(predicted.values()),sum(truth.values())))


def region_auc(foreground,background,weights):
    """Integrate from the perspective of each true pixel. Negative ties make a linear segment.

    A positive's ROC contribution is its fraction of lower background scores plus half of ties.
    Its PRO contribution is the area under its own recall step up to FPR .30, weighted by
    1 / region size. Integrate a segment partially when it straddles the FPR boundary.
    """
    neg=np.sort(background)
    if not len(foreground) or not len(neg):
        return None,None
    a=1.-np.searchsorted(neg,foreground,side='right')/len(neg)
    b=1.-np.searchsorted(neg,foreground,side='left')/len(neg)
    auc=float(1.-np.mean((a+b)/2))
    q=.30
    integral=np.maximum(q-(a+b)*.5,0.)
    crossing=(a<q)&(b>q)
    integral[crossing]=(q-a[crossing])**2/(2*(b[crossing]-a[crossing]))
    pro=float(np.average(integral,weights=weights)/q)
    return auc,pro


def category(home,root,items):
    fg=[];bg=[];mass=[]
    regions=0
    for r in items:
        g=r['ground_truth']
        f=root/r['artifacts']['maps']
        if digest(f)!=r['artifacts']['maps_sha256']:
            raise ValueError('saved map differs')
        with np.load(f,allow_pickle=False) as bundle:
            heat=bundle['heat']
            mask=bundle['mask'].astype(bool)
        if g.get('mask_path'):
            path=home/g['mask_path']
            if digest(path)!=g['mask_sha256']:
                raise ValueError('source mask differs')
            with Image.open(path) as im:
                ref=np.asarray(im.convert('L').resize((224,224),Image.Resampling.BOX))!=0
        else:
            ref=np.zeros((224,224),bool)
        if not np.array_equal(mask,ref) or abs(float(heat.max())-r['prediction']['score'])>1e-7:
            raise ValueError('reloaded prediction inconsistent')
        groups,n=label_connected(ref,structure=np.ones((3,3)))
        regions+=n
        bg.append(heat[~ref])
        if n:
            idx=groups[ref]
            area=np.bincount(idx)
            mass.append(1./area[idx])
            fg.append(heat[ref])
    b=np.concatenate(bg)
    a=np.concatenate(fg)
    w=np.concatenate(mass)
    au,pro=region_auc(a,b,w)
    # Match the production bin limits using the source array's numeric precision.
    def quantize(values):
        return np.clip(values*(65536./3.),0,65535).astype(np.uint16)
    qa,qp=region_auc(quantize(a),quantize(b),w)
    item=binary(items,'anomaly')
    result={k:item[k] for k in ('tp','fp','fn','tn','n')}
    result.update(image_auroc=item['auroc'],pixel_auroc=qa,aupro=qp,positive_pixels=int(len(a)),regions=regions)
    extra=dict(pixels=int(len(a)+len(b)),regions=regions,
               pixel_auroc_binned=qa,pixel_auroc_exact=au,delta_pixel_auroc=qa-au,
               aupro_binned=qp,aupro_exact=pro,delta_aupro=qp-pro)
    return result,extra


def check_run(home,root):
    meta=read(root/'run.json')
    if meta['status']!='completed' or meta['failed'] or digest(root/'predictions.jsonl')!=meta['prediction_hash']:
        raise ValueError('incomplete experiment')
    with (root/'predictions.jsonl').open(encoding='utf8') as f:
        data=[json.loads(s) for s in f if s.strip()]
    ds=meta['dataset_id']
    sensitivity=[]
    if ds=='D01':
        result=detection(data)
    elif ds=='D02':
        g=defaultdict(list)
        for row in data:
            g[row['ground_truth']['category']].append(row)
        by={}
        for cat,rows in sorted(g.items()):
            by[cat],diag=category(home,root,rows)
            sensitivity.append(dict(run_id=root.name,scope=meta['scope'],category=cat,**diag))
        result=dict(n=len(data),by_category=by,auc_bins=65536,pro_max_fpr=.30)
        for k in ('image_auroc','pixel_auroc','aupro'):
            result[k]=float(np.mean([r[k] for r in by.values()]))
        for k in ('tp','fp','tn','fn'):
            result[k]=int(sum(r[k] for r in by.values()))
    else:
        result=binary(data,'NG' if ds=='D03' else 'abnormal')
        if ds in ('D04','D05'):
            for grouping,fields in [('by_condition',['condition']),('by_unit',['unit']),('by_unit_condition',['unit','condition'])]:
                buckets=defaultdict(list)
                for row in data:
                    buckets[' / '.join(row['ground_truth'][k] for k in fields)].append(row)
                result[grouping]={name:binary(rows,'abnormal') for name,rows in buckets.items()}
    reference=read(root/'metrics.json')
    if ds=='D02' and reference.get('pixel_grid')!=[224,224]:
        raise ValueError('incorrect declared pixel grid')
    def numeric_fields(item,path=''):
        if isinstance(item,dict):
            return {x for k,v in item.items() for x in numeric_fields(v,path+'/'+k)}
        return {path} if isinstance(item,(int,float)) else set()
    covered=numeric_fields(result)
    remaining=numeric_fields(reference)^covered
    if remaining:
        raise ValueError('unexpected numeric field difference '+str(sorted(remaining)))
    gaps=[]
    def visit(expected,measured,path):
        if isinstance(measured,dict):
            for key,value in measured.items():
                visit(expected[key],value,path+'/'+key)
            return
        if expected is None or measured is None:
            if expected!=measured:
                raise ValueError(path+' undefined statistic mismatch')
            return
        if not math.isfinite(measured) or not math.isfinite(expected):
            raise ValueError(path+' not finite')
        error=abs(measured-expected)
        if error>1e-9:
            raise ValueError(path+' mismatch '+str((measured,expected,error)))
        gaps.append(error)
    visit(reference,result,root.name)
    if len(gaps)!=len(covered):raise ValueError('numeric coverage mismatch')
    return dict(run_id=root.name,dataset=ds,scope=meta['scope'],n=len(data),scalars=len(gaps),
              max_abs_error=max(gaps),maps=len(data) if ds=='D02' else 0,passed=True),sensitivity


def experiments(home):
    for f in sorted((home/'experiments/baseline_index').glob('*/*.json')):
        yield read(f)['run_id']
    for name in ('controls','pilot'):
        f=home/'experiments'/(name+'.json')
        if f.is_file():
            for scope,ds in read(f).items():
                yield from ds.values()
    ext=home/'experiments/extended.json'
    if ext.is_file():
        yield from read(ext).values()


def save_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--home',type=Path,default=Path(os.getenv('QC_HOME',str(Path(__file__).resolve().parents[1]))))
    p.add_argument('--out',type=Path)
    p.add_argument('--ids',nargs='+')
    a=p.parse_args()
    home=a.home.resolve()
    out=a.out or home/'reports/generated/crosscheck'
    out.mkdir(parents=True,exist_ok=True)
    start=now()
    stats=[];sensitivity=[]
    for key in sorted(set(a.ids or experiments(home))):
        print(now(),key,flush=True)
        rec,sense=check_run(home,home/'experiments/runs'/key)
        stats.append(rec)
        sensitivity.extend(sense)
        save_csv(out/'metrics.csv',stats)
        if sensitivity:
            save_csv(out/'pixel_quantization.csv',sensitivity)
    summary=dict(begin=start,end=now(),count=len(stats),passed=all(r['passed'] for r in stats),
                 scalars=sum(r['scalars'] for r in stats),predictions=sum(r['n'] for r in stats),
                 max_abs_error=max(r['max_abs_error'] for r in stats),
                 python=platform.python_version(),pillow=PIL.__version__,numpy=np.__version__,
                 scipy=scipy.__version__,sklearn=sklearn.__version__,script_sha256=digest(Path(__file__)))
    if sensitivity:
        summary.update(pixels=sum(r['pixels'] for r in sensitivity),maps=sum(r['maps'] for r in stats),
                       max_abs_pixel_auc_quantization=max(abs(r['delta_pixel_auroc']) for r in sensitivity),
                       max_abs_aupro_quantization=max(abs(r['delta_aupro']) for r in sensitivity))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(summary,flush=True)


if __name__=='__main__':
    main()
