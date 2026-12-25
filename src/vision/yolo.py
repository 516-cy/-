"""Numpy post-processing for the fixed 640 px YOLO graph."""
from __future__ import annotations
import numpy as np
from src.common import REGISTRY
CLASSES=REGISTRY['D01']['labels']

def postprocess(output,w,h,iou=.55,min_score=.001):
    if output.shape not in ((1,10,8400),(1,10,33600)):raise ValueError(f'unexpected YOLO tensor: {output.shape}')
    pred=output[0].T
    cls=pred[:,4:].argmax(axis=1)
    score=pred[:,4:].max(axis=1)
    xywh=pred[:,:4]
    xyxy=np.concatenate((xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2),axis=1)
    xyxy=np.clip(xyxy,0,640)*np.array([w,h,w,h],dtype=np.float32)/640.
    areas=np.prod(np.maximum(0,xyxy[:,2:]-xyxy[:,:2]),axis=1)
    idx=np.flatnonzero((score>=min_score)&(areas>0))
    order=idx[np.argsort(-score[idx],kind='stable')]
    boxes=[]
    while len(order) and len(boxes)<300:
        i=order[0]
        boxes.append({'class':CLASSES[int(cls[i])],'bbox':[round(float(x),4) for x in xyxy[i]],
                      'confidence':round(float(score[i]),8)})
        other=order[1:]
        lengths=np.maximum(0,np.minimum(xyxy[i,2:],xyxy[other,2:])-np.maximum(xyxy[i,:2],xyxy[other,:2]))
        intersect=lengths.prod(axis=1)
        overlap=intersect/np.maximum(areas[i]+areas[other]-intersect,1e-9)
        order=other[(cls[other]!=cls[i])|(overlap<=iou)]
    return boxes

