
"""Local crops of model proposals. Only the submitted pixels and YOLO outputs are used at inference."""
from __future__ import annotations
from PIL import Image
import numpy as np

def crop(gray,bbox):
    x,y,u,v=map(float,bbox)
    w,h=gray.size
    if w<1 or h<1 or not np.isfinite([x,y,u,v]).all() or u<=x or v<=y:
        raise ValueError('invalid proposal')
    # Follow the normalized YOLO coordinates in both dimensions for non-square uploads.
    side=max(48/640,1.7*max((u-x)/w,(v-y)/h))
    cx=(x+u)/2
    cy=(y+v)/2
    rect=(cx-side*w/2,cy-side*h/2,cx+side*w/2,cy+side*h/2)
    roi=gray.transform((64,64),Image.Transform.EXTENT,rect,resample=Image.Resampling.BILINEAR,fillcolor=127)
    return np.asarray(roi,np.uint8)

def scale(x):
    return (np.asarray(x,dtype=np.float32)/127.5-1.)[:,None]

def combine(boxes,probability):
    probs=np.asarray(probability,dtype=np.float64).reshape(-1)
    if len(probs)!=len(boxes) or not np.isfinite(probs).all() or np.any((probs<0)|(probs>1)):
        raise ValueError('invalid local verifier response')
    output=[]
    for b,p in zip(boxes,probs):
        raw=float(b['confidence'])
        final=raw*(.05+.95*float(p))**.6
        output.append(dict(b,detector_confidence=raw,verifier_probability=round(float(p),8),confidence=round(final,8)))
    return sorted(output,key=lambda item:-item['confidence'])

def rescore(image,boxes,session):
    if not boxes:return []
    with Image.open(image) as im:
        gray=im.convert('L')
        batch=scale(np.stack([crop(gray,b['bbox']) for b in boxes]))
    prob=np.concatenate([session.run(None,{'input':batch[i:i+64]})[0] for i in range(0,len(batch),64)])
    return combine(boxes,prob)
