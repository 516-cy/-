"""Export local PyTorch baselines to CPU ONNX. Compare held-out validation tensors first."""
from __future__ import annotations
import argparse,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
import onnxruntime as ort
import onnx

from src.common import HOME,MODELS,REGISTRY,revision,dump,read,lines,sha,hash_obj,now,ddir,raw_path
from src.inference import folder as registered_folder
from src.training import CFG,pretrained,seed_all
from src.vision.features import rgb,imagenet
from src.audio.features import normalize,logmel
from src.audio.wav import read_first
os.environ.setdefault('YOLO_CONFIG_DIR',str(HOME/'cache'/'ultralytics'))
os.environ.setdefault('YOLO_OFFLINE','true')

def make_model(ds,folder=None,variant='baseline'):
    base=registered_folder(ds,variant)
    if ds=='D01':
        from ultralytics import YOLO
        net=YOLO(str(base/'best.pt')).model.cpu().float().eval()
        if list(net.names.values())!=REGISTRY[ds]['labels']: raise ValueError('inconsistent YOLO label order')
        net.fuse(verbose=False)
        head=net.model[-1]
        head.export=True
        head.format='onnx'
        head.dynamic=False
        head.xyxy=False
    elif ds=='D02':
        from src.vision.train_patch import PatchBackbone
        net=PatchBackbone(pretrained(ds,folder)[0])
    elif ds=='D03':
        net=resnet18(weights=None,num_classes=2)
        net.load_state_dict(torch.load(base/'best.pth',map_location='cpu',weights_only=True))
    else:
        from src.audio.train import PumpCNN
        net=PumpCNN()
        net.load_state_dict(torch.load(base/'best.pth',map_location='cpu',weights_only=True))
    return net.cpu().eval()

def prep(ds,row,variant='baseline'):
    path=raw_path(row)
    if sha(path)!=row['sha256']:raise ValueError('modified input')
    if ds=='D01':
        return np.ascontiguousarray(rgb(path,640).transpose(2,0,1)[None]/255.,dtype=np.float32)
    if ds in ['D02','D03']:
        return imagenet([rgb(path,CFG[ds]['size'])])
    return normalize(logmel(read_first(path)),read(registered_folder('D04',variant)/'calibration.json'))[None,None]

def export(ds,folder=None,variant='baseline'):
    if variant=='pilot' and ds=='D01':raise ValueError('D01 uses train_verifier for export')
    seed_all()
    base=registered_folder(ds,variant)
    if (base/'model.json').exists():raise ValueError('model already registered, use an isolated asset root')
    if variant=='control' and ds=='D02':
        raise ValueError('Use python -m src.vision.calibrate for D02 controls')
    meta=read(base/'training.json')
    for name,expected in meta['artifacts'].items():
        if sha(base/name)!=expected:raise ValueError(f'{name} differs from training record')
    network=make_model(ds,folder,variant)
    inputs='splits'
    if variant=='pilot':inputs='inventory_full/development' if ds=='D04' else 'isolated'
    va=lines(ddir(ds)/inputs/'val.jsonl')
    if hash_obj([r['sample_id'] for r in va])!=meta['val_signature']:
        raise ValueError('validation inputs differ from training record')
    examples=[va[i] for i in np.linspace(0,len(va)-1,4,dtype=int)]
    if ds=='D01':examples=[next(r for r in va if r['boxes']),next(r for r in va if not r['boxes']),*examples[2:]]
    tensors=[torch.from_numpy(prep(ds,r,variant)) for r in examples]
    with torch.no_grad(): network(tensors[0])
    dest=base/'infer.onnx'
    torch.onnx.export(network,(tensors[0],),str(dest),input_names=['input'],output_names=['output'],
        opset_version=17,dynamo=False,do_constant_folding=True,external_data=False)
    onnx.checker.check_model(str(dest))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    opts.inter_op_num_threads=1
    ort_model=ort.InferenceSession(str(dest),opts,providers=['CPUExecutionProvider'])
    checks=[]
    for r,t in zip(examples,tensors):
        with torch.no_grad():a=network(t).cpu().numpy()
        b=ort_model.run(None,{'input':t.numpy()})[0]
        if a.shape!=b.shape: raise ValueError(f'output shape mismatch: {a.shape} {b.shape}')
        delta=np.abs(a-b)
        row=dict(sample_id=r['sample_id'],split=r['split'],max_abs=float(delta.max()),mean_abs=float(delta.mean()))
        if ds=='D01':
            row.update(max_xywh=float(delta[:,:4].max()),max_confidence=float(delta[:,4:].max()))
            ok=row['max_xywh']<.05 and row['max_confidence']<.0001
        else:
            ok=bool(np.allclose(a,b,rtol=.0003,atol=.0001))
        print(ds,row,ok,flush=True)
        checks.append(row | {'passed':ok})
        if not ok: raise ValueError('PyTorch / ONNX parity failed')
    assets=['infer.onnx']+({'D02':['banks.npz','calibration.json'],'D04':['calibration.json']}.get(ds,[]))
    if ds=='D01' and variant=='control':
        from src.vision.calibrate import calibrate_pcb
        meta['params']=calibrate_pcb(base,ort_model,meta)
        assets.append('calibration.json')
    hashes={k:sha(base/k) for k in assets}
    version={'baseline':'1.0.0+','control':'1.0.0-ctrl+','pilot':'1.0.0-pilot+'}[variant]+hash_obj(hashes)[:10]
    card=dict(dataset_id=ds,variant=variant,model_name=meta['model'],model_version=version,
              data_version=meta['dataset_version'],files=hashes,params=meta['params'],
              trained_at=meta['end'],train_git=meta['git'],exported_at=now(),export_git=revision(),
              runtime=ort.__version__,opset=17,input_shape=list(tensors[0].shape),output_shape=list(a.shape),
              format='ONNX float32 CPU',parity=checks)
    if variant=='pilot':
        card['training_version']=meta['dataset_version']
        card['data_version']=read(ddir(ds)/'splits/quality.json')['version']
    dump(base/'model.json',card)
    if ds=='D04':
        dump(base.parent/'D05'/'model.json',card | dict(dataset_id='D05',parent='D04',transfer='frozen'))
    print('registered',ds,version,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('datasets',nargs='+',choices=['D01','D02','D03','D04'])
    ap.add_argument('--weights',type=Path)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--control',action='store_true')
    group.add_argument('--pilot',action='store_true')
    a=ap.parse_args()
    for ds in a.datasets:export(ds,a.weights,'pilot' if a.pilot else 'control' if a.control else 'baseline')
