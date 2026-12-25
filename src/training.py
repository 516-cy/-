"""Shared training provenance. Runtime inference does not require PyTorch."""
from __future__ import annotations
import os,random,platform
from pathlib import Path
import numpy as np
import torch
from src.common import ROOT,HOME,MODELS,SEED,ddir,read,lines,sha,hash_obj,revision,dump,now

CFG=read(ROOT/'configs/baselines.json')

def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True

def development(ds,isolated=False):
    # Train programs never open the test manifest.
    splits=ddir(ds)/('isolated' if isolated else 'splits')
    if isolated:
        if ds not in ('D02','D03'):raise ValueError('invalid isolated dataset')
        info=read(splits/'quality.json')
        if (info['source_version']!=read(ddir(ds)/'splits/quality.json')['version'] or
            any(sha(splits/(s+'.jsonl'))!=info[s+'_sha256'] for s in ('train','val'))):
            raise ValueError('isolated development inputs changed')
    tr,va=lines(splits/'train.jsonl'),lines(splits/'val.jsonl')
    if isolated and any(r['dataset_version']!=info['version'] for r in tr+va):
        raise ValueError('wrong development version')
    if not tr or not va: raise ValueError('empty development split')
    for part,tag in [(tr,'train'),(va,'val')]:
        if not all(x['split']==tag and x['dataset_id']==ds for x in part): raise ValueError('split mismatch')
    for key in ['sha256','group_id']:
        if {r[key] for r in tr}&{r[key] for r in va}: raise ValueError('split leak '+key)
    return tr,va

def begin(ds,params,tr,va,variant="baseline"):
    seed_all()
    from src.inference import folder
    dest=folder(ds,variant)
    if (dest/'model.json').is_file():raise ValueError('frozen model exists, use an isolated asset root')
    dest.mkdir(parents=True,exist_ok=True)
    meta=dict(dataset_id=ds,variant=variant,model=CFG[ds]['name'],dataset_version=tr[0]['dataset_version'],
        seed=SEED,git=revision(),start=now(),params=params,train_count=len(tr),val_count=len(va),
        train_signature=hash_obj([r['sample_id'] for r in tr]),val_signature=hash_obj([r['sample_id'] for r in va]),
        train_groups=sorted(set(r['group_id'] for r in tr)) if ds in ('D01','D04') else None,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        torch=torch.__version__,python=platform.python_version(),numpy=np.__version__)
    dump(dest/'training_inputs.json',{'train':[r['sample_id'] for r in tr],'val':[r['sample_id'] for r in va]})
    dump(dest/'started.json',meta)
    return dest,meta

def finish(dest,meta,files,**extra):
    meta.update(end=now(),artifacts={str(p.relative_to(dest).as_posix()):sha(p) for p in files},**extra)
    dump(dest/'training.json',meta)
    print(meta['model'],'complete',meta['end'],meta['artifacts'],flush=True)

def pretrained(ds,folder=None):
    name=CFG[ds]['weights']
    p=(Path(folder) if folder else MODELS/'pretrained')/name
    if not p.is_file(): raise FileNotFoundError(f'{name} missing. See README for sources.')
    checksum=sha(p)
    expected={'D01':'0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
        'D02':'95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8','D03':'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'}[ds]
    if not checksum.startswith(expected):raise ValueError('unexpected pretrained weights checksum')
    return p,checksum
