import numpy as np
from src.vision.features import smooth_patch_grid, patch_distances,imagenet,read_mask
from src.vision.train_pcb import yolo_label

def test_yolo_conversion():
    result=yolo_label({'class':'open','bbox':[0,0,20,40]},100,100)
    assert list(map(float,result.split()))==[0,.1,.2,.2,.4]

def test_patch_distance_and_map():
    q=np.array([[0,1],[3,0]],np.float32)
    bank=np.array([[1,1],[9,9]],np.float32)
    assert np.allclose(patch_distances(q,bank), [1,np.sqrt(5)])
    a=smooth_patch_grid(np.ones((28,28),np.float32))
    assert a.shape==(224,224) and np.allclose(a,1)
    grid=np.zeros((28,28),np.float32);grid[14,10]=1.
    y,x=np.unravel_index(smooth_patch_grid(grid).argmax(),(224,224))
    assert 111<=y<=121 and 79<=x<=89

def test_classification_scaling_and_normal_mask():
    x=imagenet(np.full((2,160,160,3),255,np.uint8))
    assert x.shape==(2,3,160,160) and x.dtype==np.float32
    assert np.isclose(x[0,0,1,1],(1-.485)/.229)
    assert not read_mask(None).any()
