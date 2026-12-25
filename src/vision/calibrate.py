"""Validation-only controls for PCB and MVTec. No test manifests opened."""
from __future__ import annotations
from collections import defaultdict
import argparse,shutil,sys,os
from pathlib import Path
import numpy as np
import onnxruntime as ort
from src.common import MODELS,ddir,raw_path,read,lines,sha,hash_obj,now,revision,dump,write_csv
from src.vision.features import rgb
from src.vision.yolo import postprocess
from src.evaluation.metrics import match_one,prf
from src.inference import verify_model,model,defaults

def spatial_stats(maps):
    if len(maps)<2:raise ValueError('Need at least two normal maps')
    a=np.asarray(maps,dtype=np.float64)
    mu=.5*(a.mean(0)+a.mean())
    scale=np.maximum(a.std(0),max(.5*a.std(),1e-6))
    return np.stack([mu,scale]).astype(np.float32)

def adjust(heat,stats):
    z=np.maximum(np.float32(0),(heat-stats[0])/stats[1])
    return (z/(1+z)).astype(np.float32)

def held_out(maps):
    if len(maps)<3:raise ValueError('at least three maps required')
    return np.stack([adjust(x,spatial_stats(np.delete(maps,i,axis=0))) for i,x in enumerate(maps)])

def thermal():
    parent=MODELS/'D02'
    card=verify_model('D02')
    teacher=model('D02')
    args=defaults('D02')
    out=MODELS/'controls'/'D02'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'model.json').exists():raise FileExistsError('D02 control already registered')
    meta=read(parent/'training.json')
    meta.update(variant='control',model='PatchCore · 空间校准',parent=card['model_version'],git=revision(),start=now(),
                parent_fit_git=card['train_git'],device='ONNX Runtime CPU',parent_started=meta['start'])
    cfg=meta['params']|dict(pixel_quantile=.999,spatial_calibration=True,leave_one_out=True,shrink=.5)
    meta.update(params=cfg)
    val=lines(ddir('D02')/'splits/val.jsonl')
    folds=defaultdict(list)
    for row in val:
        if row['split']!='val' or row['label']!='normal':raise ValueError('normal validation set only')
        if row['dataset_version']!=card['data_version']:raise ValueError('version mismatch')
        folds[row['category']].append(row)
    if hash_obj([r['sample_id'] for r in val])!=meta['val_signature']:raise ValueError('validation signature changed')
    if set(folds)!=set(teacher.banks):raise ValueError('missing categories')
    for f in ['training_inputs.json','infer.onnx','banks.npz']:
        shutil.copyfile(parent/f,out/f)
    dump(out/'started.json',meta)
    stats={};spatial={}
    for cat,rows in sorted(folds.items()):
        heat=[]
        for r in rows:
            p=raw_path(r)
            if sha(p)!=r['sha256']:raise ValueError('input changed')
            heat.append(teacher.infer(p,args,cat)[1]['heat'])
        maps=np.stack(heat)
        calibrated=held_out(maps)
        stats[cat]={'category':cat,'train':teacher.stats[cat]['train'],'val':len(rows),
            'threshold':float(np.quantile(calibrated.max((1,2)),cfg['image_quantile'])),
            'pixel_threshold':float(np.quantile(calibrated,cfg['pixel_quantile']))}
        spatial[cat]=spatial_stats(maps)
        print(stats[cat],flush=True)
        write_csv(out/'category_fit.csv',list(stats.values()))
    np.savez_compressed(out/'spatial.npz',**spatial)
    dump(out/'calibration.json',stats)
    files={f:sha(out/f) for f in ['infer.onnx','banks.npz','calibration.json','spatial.npz']}
    assert files['infer.onnx']==card['files']['infer.onnx'] and files['banks.npz']==card['files']['banks.npz']
    meta.update(end=now(),artifacts=files,selection='normal validation leave-one-out image q95 and pixel q99.9')
    dump(out/'training.json',meta)
    result=card|dict(variant='control',model_name=meta['model'],model_version='1.0.0-ctrl+'+hash_obj(files)[:10],
        trained_at=meta['end'],params=cfg,files=files,train_git=meta['git'],export_git=revision(),exported_at=now(),
        parent_version=card['model_version'],graph_parity='unchanged ONNX and memory bank, parity from corresponding parent')
    dump(out/'model.json',result)
    print(verify_model('D02','control')['model_version'],flush=True)

def validate_pcb(rows):
    # A stricter score cutoff never changes higher-scored greedy matches.
    prepared=[(len(r['ground_truth']['boxes']),match_one(r,True)[0]) for r in rows]
    total=sum(n for n,_ in prepared)
    points=[]
    for step in range(5,96):
        threshold=step/100
        tp=fp=neg=0
        for n,p in prepared:
            keep=[i for i in p if i['confidence']>=threshold]
            hits=sum(i['status']=='tp' for i in keep)
            tp+=hits;fp+=len(keep)-hits
            neg+=int(n==0 and bool(keep))
        d=prf(tp,fp,total-tp)
        f05=1.25*tp/(1.25*tp+fp+.25*(total-tp))
        points.append(dict(confidence=threshold,normal_with_fp=neg,f05=f05,**d))
    feasible=[row for row in points if row['recall']>=.85]
    if feasible:
        best=max(feasible,key=lambda x:(x['f05'],-x['normal_with_fp'],x['recall'],-abs(x['confidence']-.25)))
    else:
        best=max(points,key=lambda x:(x['recall'],x['f05'],-x['normal_with_fp'],-abs(x['confidence']-.25)))
    return best,points

def calibrate_pcb(out,session,meta):
    val=lines(ddir('D01')/'splits/val.jsonl')
    if hash_obj([r['sample_id'] for r in val])!=meta['val_signature']:raise ValueError('wrong validation set')
    if any(r['group_id']!='group77000' or r['split']!='val' for r in val):raise ValueError('wrong board')
    rows=[];cfg=dict(meta['params'])
    for r in val:
        p=raw_path(r)
        if r['sha256']!=sha(p):raise ValueError('changed validation input')
        x=np.ascontiguousarray(rgb(p,640).transpose(2,0,1)[None]/np.float32(255))
        raw=session.run(None,{'input':x})[0]
        boxes=postprocess(raw,r['width'],r['height'],cfg['nms_iou'],cfg['min_score'])
        rows.append(dict(sample_id=r['sample_id'],ground_truth={'boxes':r['boxes']},prediction={'boxes':boxes,'threshold':.25}))
    from src.common import write_lines
    write_lines(out/'validation_predictions.jsonl',rows)
    best,points=validate_pcb(rows)
    write_csv(out/'validation_curve.csv',points)
    dump(out/'calibration.json',dict(selected=best,default=next(r for r in points if r['confidence']==.25),
         board='group77000',n=len(val),rule='F0.5 subject to recall >= .85, see second_controls_plan.md'))
    print('Selected on group77000',best,flush=True)
    return cfg|{'confidence':best['confidence']}

if __name__=='__main__':thermal()
