"""Scientific display layers are computed from scored arrays and original labels."""
from pathlib import Path
from io import BytesIO
from functools import lru_cache
import numpy as np
from PIL import Image
from src.common import real_path,safe_child,sha,read
from src.audio.wav import preview,read_first
from src.audio.features import logmel,describe
from src.evaluation.metrics import load_pixel

MEL_COLORS=np.array([[9,22,44],[31,50,112],[43,94,162],[30,149,182],[38,197,180],[169,224,149],[253,215,100],[249,104,61]],np.float32)
HEAT_COLORS=np.array([[16,31,100],[28,85,190],[38,163,226],[64,213,174],[245,220,70],[251,118,38],[206,31,47]],np.float32)

def colors(values,scheme):
    t=np.clip(values,0,1)*(len(scheme)-1)
    lo=np.floor(t).astype(np.int32)
    hi=np.minimum(len(scheme)-1,lo+1)
    frac=(t-lo)[...,None]
    return np.round(scheme[lo]*(1-frac)+scheme[hi]*frac).astype(np.uint8)

def png(im):
    buf=BytesIO()
    im.save(buf,format='PNG',compress_level=4)
    return buf.getvalue()

def view_layer(root,row,layer):
    g=row.get('ground_truth') or {}
    if layer=='mask':
        if not g.get('mask_path'):return png(Image.new('L',(224,224),0))
        with Image.open(real_path(g['mask_path'])) as im:return png(im.convert('L'))
    if layer in ('heat','overlay','errors'):
        heat,mask=load_pixel(root,row)
        px=row['prediction']['pixel_threshold']
        ratio=heat/max(px,1e-9)
        arr=colors((ratio-.38)/.92,HEAT_COLORS)
        if layer=='errors':
            active=ratio>=1.
            arr=np.zeros((*active.shape,3),np.uint8)
            arr[:]=[21,37,57]
            arr[active&mask]=[25,201,157]
            arr[active&~mask]=[249,161,57]
            arr[~active&mask]=[242,74,96]
            return png(Image.fromarray(arr).resize((672,672),Image.Resampling.NEAREST))
        heat_im=Image.fromarray(arr).resize((640,640),Image.Resampling.BILINEAR)
        if layer=='overlay':
            with Image.open(real_path(row['input_path'])) as im:
                org=im.convert('RGB').resize((640,640),Image.Resampling.BILINEAR)
            a=Image.fromarray((np.clip((ratio-.55)*1.45,.13,.78)*255).astype(np.uint8)).resize((640,640))
            heat_im=Image.composite(heat_im,org,a)
        return png(heat_im)
    if layer=='mel':
        mel,_=signal(root,row)
        arr=colors((mel[::-1,:]+85)/60,MEL_COLORS)
        return png(Image.fromarray(arr).resize((994,256),Image.Resampling.BILINEAR))
    raise ValueError('未知图层')

def signal(root,row):
    a=row.get('artifacts') or {}
    if a.get('signal'):
        f=safe_child(root,a['signal'])
        if sha(f)!=a['signal_sha256']:raise ValueError('频谱校验不符')
        with np.load(f,allow_pickle=False) as z:return z['mel'],z['waveform'].tolist()
    x=read_first(real_path(row['input_path']))
    mel=logmel(x)
    return mel,describe(x,mel)['waveform']
