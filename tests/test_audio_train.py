import numpy as np
import torch
from src.audio.train import PumpCNN,val_statistics
from src.audio.features import normalize

def test_held_out_threshold():
    y=np.array([0,0,1,1])
    assert val_statistics(y,np.array([.1,.3,.7,.8]))==(1.,.5,1.)
    assert val_statistics(y,np.array([.1,.1,.1,.1]))==(.5,.5,.5)

def test_feature_shapes():
    v=normalize(np.zeros((3,64,497),np.float32),{'mean':[0.]*64,'std':[1.]*64})
    with torch.inference_mode():
        assert PumpCNN().eval()(torch.from_numpy(v[:,None])).shape==(3,)
