"""A development-only view with additional cross-split similarity barriers.

Uses pixel comparisons and source groups only. Keeps the original test and candidate manifests intact.
"""
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.check_similarity import thumbnail,transform,full,descriptors,corr
from src.common import ddir,read,lines,raw_path,hash_obj,sha,write_lines,write_csv,dump,now,revision

CUT={'D03':.990,'D02':.995}


def screens(ds,src,ref,images,fullsize):
    """Identify a sufficient exclusion witness for each source member in the dev partition."""
    if not src or not ref:return []
    queries=np.stack([images[x['sample_id']] for x in src])
    targets=np.stack([images[x['sample_id']] for x in ref])
    reference=descriptors(targets)
    positive={}
    coarse=CUT[ds]
    for op in range(8):
        remaining=[j for j in range(len(src)) if j not in positive]
        if not remaining:break
        aligned=np.moveaxis(transform(np.moveaxis(queries[remaining],0,-1),op),-1,0)
        scores=descriptors(aligned)@reference.T
        for i,j in zip(*np.nonzero(scores>=coarse-.00001)):
            k=remaining[i]
            if k in positive:continue
            r=src[k];other=ref[j]
            # Resolve threshold-boundary candidates in float64, independent of BLAS rounding.
            q=aligned[i].reshape(32,4,32,4).mean((1,3))
            t=targets[j].reshape(32,4,32,4).mean((1,3))
            c=corr(q,t)
            if c<coarse:continue
            check=dict(development_id=r['sample_id'],split=r['split'],matched_id=other['sample_id'],
                    matched_split=other['split'],group_id=r['group_id'],mirror=op>=4,ccw=(op%4)*90,
                    corr32=float(c),corr128=None,native_corr=None,native_mae=None)
            if ds=='D02':
                c128=corr(aligned[i],targets[j])
                if c128<.995:continue
                def get(row):
                    name=row['sample_id']
                    if name not in fullsize:fullsize[name]=full(row)
                    return fullsize[name]
                a=transform(get(r),op)
                b=get(other)
                if a.shape!=b.shape:continue
                mae=float(np.mean(np.abs(a.astype(np.int16)-b.astype(np.int16))))
                if mae>3:continue
                native=corr(a,b)
                if native<.995:continue
                check.update(corr128=c128,native_corr=native,native_mae=mae)
            positive[k]=check
    return [positive[k] for k in sorted(positive)]


def project(ds,by_split):
    refs=by_split['test']
    val=by_split['val']
    train=by_split['train']
    def load(r):
        if sha(raw_path(r))!=r['sha256']:raise ValueError('input digest mismatch')
        return r['sample_id'],thumbnail(r)
    with ThreadPoolExecutor(max_workers=4) as pool:
        images=dict(pool.map(load,train+val+refs))
    fullsize={}
    support=screens(ds,val+train,refs,images,fullsize)
    discard={x['group_id'] for x in support}
    def keep(rows):
        return [r for r in rows if r['group_id'] not in discard]
    restored_val=keep(val)
    support+=screens(ds,keep(train),restored_val,images,fullsize)
    discard.update(x['group_id'] for x in support)
    restored_train=keep(train)
    return restored_train,restored_val,support


def prepare(ds):
    root=ddir(ds)
    target=root/'isolated'
    source=root/'splits'
    start=now()
    groups=defaultdict(lambda:defaultdict(list))
    original={}
    for split in ('train','val','test'):
        rows=original[split]=lines(source/(split+'.jsonl'))
        for r in rows:
            if r['split']!=split or r['dataset_id']!=ds:raise ValueError('split mismatch')
            # Only the identity, image, group and optional product category cross into matching.
            item={k:r[k] for k in ('split','dataset_id','group_id','sample_id','source_path','sha256')}
            groups[r.get('category','all')][split].append(item)
    kept=set()
    evidence=[];counts=[]
    for cat,sides in sorted(groups.items()):
        tr,va,witness=project(ds,sides)
        kept.update(x['sample_id'] for x in tr+va)
        evidence+=witness
        counts.append(dict(category=cat,train_before=len(sides['train']),train=len(tr),
                           val_before=len(sides['val']),val=len(va),test=len(sides['test'])))
        print(ds,cat,counts[-1],flush=True)
    if any(v['val']<1 or v['train']<1 for v in counts):
        raise ValueError('at least one group lacks development data')
    signatures={s:[r['sample_id'] for r in original[s] if r['sample_id'] in kept] for s in ('train','val')}
    base=read(source/'quality.json')['version']
    selection=hash_obj(dict(base=base,kept=signatures,method='D4-screen-v1'))
    version='isolated-'+selection[:12]
    if (target/'quality.json').exists() and read(target/'quality.json')['version']!=version:
        raise ValueError('isolated manifest changed, use a new asset root')
    masks={r['group_id']:r for r in evidence}
    omitted=[];retained={}
    for split in ('train','val'):
        retained[split]=[dict(r,dataset_version=version,source_version=base)
                         for r in original[split] if r['sample_id'] in kept]
        for r in original[split]:
            if r['sample_id'] in kept:continue
            w=masks[r['group_id']]
            omitted.append(dict(sample_id=r['sample_id'],source_path=r['source_path'],split=split,
                group_id=r['group_id'],witness=w['development_id'],other_id=w['matched_id'],other_split=w['matched_split']))
        if any(r['group_id'] in masks for r in retained[split]):
            raise ValueError('group kept after exclusion')
        write_lines(target/(split+'.jsonl'),retained[split])
    write_csv(target/'by_category.csv',counts)
    write_csv(target/'excluded.csv',omitted,['sample_id','source_path','split','group_id','witness','other_id','other_split'])
    write_csv(target/'witness.csv',evidence,['development_id','split','matched_id','matched_split',
                  'group_id','mirror','ccw','corr32','corr128','native_corr','native_mae'])
    audit=dict(dataset=ds,source_version=base,version=version,started=start,finished=now(),commit=revision(),
        rule='eight transformations, 32px correlation >= 0.990 for casting; MVTec >=0.995 at all scales and native MAE<=3',
        selection_sha256=selection,script_sha256=sha(Path(__file__)),test_sha256=sha(source/'test.jsonl'),
        train_sha256=sha(target/'train.jsonl'),val_sha256=sha(target/'val.jsonl'),exclusions_sha256=sha(target/'excluded.csv'),
        witnesses_sha256=sha(target/'witness.csv'),excluded=len(omitted),witnesses=len(evidence),counts=counts,
        train=len(retained['train']),val=len(retained['val']),test=len(original['test']),
        retained={s:dict(Counter(r['label'] for r in sub)) for s,sub in retained.items()})
    dump(target/'quality.json',audit)
    print(now(),version,audit['train'],audit['val'],audit['test'],audit['excluded'],flush=True)
    return audit


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('datasets',nargs='+',choices=['D02','D03'])
    for ds in p.parse_args().datasets:prepare(ds)
