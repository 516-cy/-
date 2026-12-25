"""Extra, non-destructive cross-split image similarity check. See docs/reviews/similarity-plan.md."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import os
import argparse
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ddir,read,sha,lines,dump,write_csv,now,revision,raw_path


def transform(x,code):
    return np.rot90(x[:,::-1] if code>=4 else x,code%4,axes=(0,1))


def thumbnail(row):
    with Image.open(raw_path(row)) as im:
        small=im.convert('L').resize((128,128),Image.Resampling.BOX)
        return np.array(small,dtype=np.uint8)


def full(row):
    with Image.open(raw_path(row)) as im:
        return np.array(im.convert('L'),dtype=np.uint8)


def descriptors(data):
    x=data.astype(np.float32).reshape((-1,32,4,32,4)).mean(axis=(2,4)).reshape((-1,1024))
    x-=x.mean(axis=1,keepdims=True)
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def nearest(query,bank):
    rows=len(query)
    best=np.full(rows,-np.inf)
    take=np.zeros(rows,int)
    code=np.zeros(rows,int)
    refs=descriptors(bank)
    inputs=np.moveaxis(query,0,-1)
    for i in range(8):
        q=descriptors(np.moveaxis(transform(inputs,i),-1,0))
        batch=q@refs.T
        idx=batch.argmax(axis=1)
        scores=batch[np.arange(rows),idx]
        mask=scores>best
        take[mask]=idx[mask]
        code[mask]=i
        best[mask]=scores[mask]
    return take.tolist(),code.tolist(),best.tolist()


def corr(a,b):
    x=a.astype(np.float64).ravel()
    y=b.astype(np.float64).ravel()
    x-=x.mean();y-=y.mean()
    denom=np.linalg.norm(x)*np.linalg.norm(y)
    if denom==0:return float(np.array_equal(a,b))
    return float(x@y/denom)


def audit(ds,out):
    folder=ddir(ds)/'splits'
    groups=defaultdict(lambda:defaultdict(list))
    for split in ['train','val','test']:
        for r in lines(folder/(split+'.jsonl')):
            groups[r.get('category','all')][split].append(r)
    findings=[]
    comparisons=0
    for name,sides in sorted(groups.items()):
        with ThreadPoolExecutor(max_workers=4) as pool:
            tests=sides['test']
            test_imgs=np.stack(list(pool.map(thumbnail,tests)))
            for split in ('train','val'):
                refs=sides[split]
                ref_imgs=np.stack(list(pool.map(thumbnail,refs)))
                matches,ops,score=nearest(test_imgs,ref_imgs)
                comparisons+=8*len(tests)*len(refs)
                for i,(j,op,s) in enumerate(zip(matches,ops,score)):
                    a=tests[i]
                    b=refs[j]
                    if a['group_id']==b['group_id'] or a['sha256']==b['sha256']:
                        raise ValueError('unexpected source overlap')
                    c=corr(transform(test_imgs[i],op),ref_imgs[j])
                    row=dict(dataset=ds,category=name,test_id=a['sample_id'],test_path=a['source_path'],
                          test_label=a['label'],other_split=split,other_id=b['sample_id'],
                          other_path=b['source_path'],other_label=b['label'],mirror=op>=4,
                          counterclockwise=(op%4)*90,corr32=round(s,8),corr128=round(c,8),
                          native_corr=None,native_mae=None,exact_gray=False,review=False)
                    if c>=.995:
                        x=transform(full(a),op)
                        y=full(b)
                        if x.shape==y.shape:
                            nc=corr(x,y)
                            mae=float(np.mean(np.abs(x.astype(np.int16)-y.astype(np.int16))))
                            row.update(native_corr=round(nc,9),native_mae=round(mae,5),exact_gray=bool(np.array_equal(x,y)),
                                       review=bool(nc>=.995 and mae<=3))
                    findings.append(row)
                del ref_imgs
            del test_imgs
    findings.sort(key=lambda r:(-r['corr128'],r['test_id']))
    write_csv(out/(ds+'.csv'),findings)
    return dict(dataset=ds,manifest_sha256=sha(folder/'manifest.jsonl'),comparisons=comparisons,
         test_count=len({r['test_id'] for r in findings}),shortlist=len(findings),
         max_corr_128=max(r['corr128'] for r in findings),median_corr_128=float(np.median([r['corr128'] for r in findings])),
         full_checked=sum(r['native_corr'] is not None for r in findings),
         matches=sum(r['exact_gray'] for r in findings),
         review_pairs=sum(r['review'] for r in findings),review_cases=len({r['test_id'] for r in findings if r['review']}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HOME/'reports/generated/similarity')
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    records=[]
    start=now()
    for ds in ('D03','D01','D02'):
        print(now(),ds,flush=True)
        records.append(audit(ds,args.out))
        print(records[-1],flush=True)
        write_csv(args.out/'summary.csv',records)
    dump(args.out/'summary.json',dict(start=start,end=now(),git=revision(),script=sha(Path(__file__)),data=records,
        method='8 transforms, within dataset and D02 category, 1 nearest per split by 32px centered correlation, 128px recheck, native 0.995 and MAE<=3'))
    print('checked all',flush=True)


if __name__=='__main__':
    main()
