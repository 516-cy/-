"""Model registry and inference. All user-facing paths are project relative."""
from __future__ import annotations
import os,time,math,threading
from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image
from src.common import MODELS, REGISTRY, read,sha,hash_obj
from src.vision.features import rgb,imagenet,patch_distances,smooth_patch_grid
from src.vision.yolo import postprocess
from src.audio.features import logmel,normalize,describe
from src.audio.wav import read_first

def folder(ds,variant='baseline'):
    if ds not in REGISTRY:raise KeyError(ds)
    if variant=='baseline':return MODELS/ds
    if variant=='control':return MODELS/'controls'/ds
    if variant=='pilot':return MODELS/'pilot'/ds
    raise ValueError('所选任务没有该对照模型')

def card(ds,variant='baseline'):
    if ds not in REGISTRY: raise KeyError(ds)
    return read(folder(ds,variant)/'model.json')

def base(ds,variant='baseline'):
    return folder('D04' if ds=='D05' else ds,variant)

def defaults(ds,variant='baseline'):
    m=card(ds,variant)
    p=m['params']
    if ds=='D01':return dict(confidence=p['confidence'],nms_iou=p['nms_iou'],match_iou=.5,min_score=p['min_score'],size=640)
    if ds=='D02':return dict(image_scale=1.,pixel_scale=1.,localization_iou=p['localization_iou'],size=224)
    if ds=='D03':return dict(threshold=p['threshold'],size=p['size'])
    return dict(threshold=read(base(ds,variant)/'calibration.json')['threshold'],sample_rate=16000,channel=0,n_mels=64)

LIMITS={'D01':{'confidence':(.001,1.),'nms_iou':(.05,.95)},
        'D02':{'image_scale':(.5,2.),'pixel_scale':(.5,2.)},
        'D03':{'threshold':(0.,1.)},'D04':{'threshold':(0.,1.)},'D05':{'threshold':(0.,1.)}}

def params(ds,custom=None,variant='baseline'):
    p=defaults(ds,variant)
    for k,v in (custom or {}).items():
        if k not in LIMITS[ds] or isinstance(v,bool) or not isinstance(v,(float,int)):
            raise ValueError(f'不支持的参数 {k}')
        lo,hi=LIMITS[ds][k]
        if not math.isfinite(v) or not lo<=v<=hi:raise ValueError(f'{k} 必须在 {lo} 和 {hi} 之间')
        p[k]=float(v)
    return p

def verify_model(ds,variant='baseline'):
    m=card(ds,variant)
    if m['dataset_id']!=ds or (ds=='D05' and m['parent']!='D04'):raise ValueError('模型登记错配')
    for f,h in m['files'].items():
        if sha(base(ds,variant)/f)!=h:raise ValueError(f'{ds} 模型文件校验未通过 {f}')
    if not m['model_version'].endswith(hash_obj(m['files'])[:10]):raise ValueError('模型版本校验未通过')
    return m

class Predictor:
    def __init__(self,ds,variant='baseline'):
        import onnxruntime as ort
        self.ds=ds
        self.meta=verify_model(ds,variant)
        path=base(ds,variant)
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=min(4,int(os.getenv('QC_THREADS','3')))
        opts.inter_op_num_threads=1
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.session=ort.InferenceSession(str(path/'infer.onnx'),opts,providers=['CPUExecutionProvider'])
        self.verifier=None
        if ds=='D01' and 'verifier.onnx' in self.meta['files']:
            self.verifier=ort.InferenceSession(str(path/'verifier.onnx'),opts,providers=['CPUExecutionProvider'])
        if ds in ['D02','D04','D05']:self.stats=read(path/'calibration.json')
        if ds=='D02':
            with np.load(path/'banks.npz',allow_pickle=False) as f:
                self.banks={k:f[k] for k in f.files}
            self.spatial=None
            if 'spatial.npz' in self.meta['files']:
                with np.load(path/'spatial.npz',allow_pickle=False) as z:
                    self.spatial={k:z[k] for k in z.files}

    def run(self,x):
        y=self.session.run(None,{'input':np.ascontiguousarray(x,dtype=np.float32)})[0]
        if not np.isfinite(y).all():raise ValueError('模型输出包含非有限值')
        return y

    def infer(self,path,p,category=None):
        t=time.perf_counter()
        art={}
        if self.ds=='D01':
            with Image.open(path) as im:w,h=im.size
            out=self.run(rgb(path,640).transpose(2,0,1)[None]/np.float32(255))
            boxes=postprocess(out,w,h,p['nms_iou'],p['min_score'])
            if self.verifier is not None:
                from src.vision.verifier import rescore
                boxes=rescore(path,boxes,self.verifier)
            visible=[b for b in boxes if b['confidence']>=p['confidence']]
            result=dict(label='defect' if visible else 'normal',score=boxes[0]['confidence'] if boxes else 0.,
                        boxes=boxes,detections=len(visible),width=w,height=h,threshold=p['confidence'])
        elif self.ds=='D02':
            if category not in self.banks:raise ValueError('请指定已训练的 MVTec 品类')
            q=self.run(imagenet([rgb(path,224)]))[0]
            grid=patch_distances(q,self.banks[category]).reshape(28,28)
            heat=smooth_patch_grid(grid)
            if self.spatial is not None:
                from src.vision.calibrate import adjust
                heat=adjust(heat,self.spatial[category])
            stats=self.stats[category]
            tau=stats['threshold']*p['image_scale']
            px=stats['pixel_threshold']*p['pixel_scale']
            score=float(heat.max())
            result=dict(label='anomaly' if score>=tau else 'normal',score=score,threshold=tau,
                        pixel_threshold=px,category=category,relative_score=score/tau,
                        predicted_pixels=int((heat>=px).sum()))
            art={'heat':heat}
        elif self.ds=='D03':
            logits=self.run(imagenet([rgb(path,p['size'])]))[0].astype(np.float64)
            probs=np.exp(logits-logits.max());probs/=probs.sum()
            label='NG' if probs[1]>=p['threshold'] else 'OK'
            result=dict(label=label,score=float(probs[1]),threshold=p['threshold'],
                        confidence=float(probs[int(label=='NG')]),probabilities=dict(OK=float(probs[0]),NG=float(probs[1])))
        else:
            x=read_first(path)
            mel=logmel(x)
            features=normalize(mel,self.stats)
            logit=float(self.run(features[None,None])[0])
            score=1/(1+math.exp(-max(-80,min(80,logit))))
            desc=describe(x,mel)
            art=dict(mel=mel,waveform=desc.pop('waveform'))
            result=dict(label='abnormal' if score>=p['threshold'] else 'normal',score=score,
                        threshold=p['threshold'],signal=desc)
        result['elapsed_ms']=round((time.perf_counter()-t)*1000,3)
        return result,art

@lru_cache(maxsize=5)
def _obtain(ds,version,variant):
    return Predictor(ds,variant)

def model(ds,variant='baseline'):
    return _obtain(ds,card(ds,variant)['model_version'],variant)
