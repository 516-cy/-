"""Runtime-safe feature transforms shared by training, upload and batch inference."""
from pathlib import Path
import numpy as np
from PIL import Image

MEAN=np.array([.485,.456,.406],np.float32)[None,:,None,None]
STD=np.array([.229,.224,.225],np.float32)[None,:,None,None]

def rgb(path,size):
    with Image.open(path) as im:
        if im.width*im.height>30_000_000 or min(im.size)<8:
            raise ValueError('图片尺寸超出支持范围')
        return np.asarray(im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR),dtype=np.uint8)

def imagenet(batch):
    x=np.asarray(batch,dtype=np.float32).transpose(0,3,1,2)/255
    return np.ascontiguousarray((x-MEAN)/STD,dtype=np.float32)

def smooth_patch_grid(grid,size=224):
    # Resize 28 x 28 nearest-neighbor distances, then use a three-pass separable box filter.
    a=np.array(Image.fromarray(np.asarray(grid,dtype=np.float32)).resize((size,size),Image.Resampling.BILINEAR))
    for _ in range(3):
        for axis in (0,1):
            pad=[(0,0),(0,0)]
            pad[axis]=(3,3)
            b=np.pad(a,pad,mode='reflect')
            cs=np.cumsum(b,axis=axis,dtype=np.float64)
            if axis==0: a=(cs[6:]-np.pad(cs[:-7],((1,0),(0,0))))/7.
            else: a=(cs[:,6:]-np.pad(cs[:,:-7],((0,0),(1,0))))/7.
    return a.astype(np.float32)

def patch_distances(query,bank):
    x=np.ascontiguousarray(query,dtype=np.float32)
    y=np.ascontiguousarray(bank,dtype=np.float32)
    d=(x*x).sum(1,keepdims=True)+(y*y).sum(1)-2*(x@y.T)
    return np.sqrt(np.maximum(0,d.min(axis=1)))

def read_mask(path,size=224):
    if not path:return np.zeros((size,size),dtype=bool)
    with Image.open(path) as im:
        # Area interpolation with nonzero support keeps sub-patch defects visible.
        return np.asarray(im.convert('L').resize((size,size),Image.Resampling.BOX))>0
