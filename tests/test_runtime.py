import numpy as np
from src.vision.yolo import postprocess
from src.inference import LIMITS,params
import pytest

def test_same_class_suppression_and_mapping():
    y=np.zeros((1,10,8400),np.float32)
    y[0,:4,:3]=np.array([[320,320,40,80]]*3).T
    y[0,4,:2]=[.9,.8]
    y[0,9,2]=.7
    boxes=postprocess(y,320,1280)
    assert [r['class'] for r in boxes]==['open','pin-hole']
    assert boxes[0]['bbox']==[150.,560.,170.,720.]

def test_param_constraints(monkeypatch):
    import src.inference as i
    monkeypatch.setattr(i,'defaults',lambda ds,variant:{'threshold':.5})
    for invalid in [1.5,-1,None,True,float('nan')]:
        with pytest.raises(ValueError):params('D03',{'threshold':invalid})
    with pytest.raises(ValueError):params('D03',{'nms_iou':.8})
    assert params('D03',{'threshold':.7})=={'threshold':.7}
