import numpy as np
import pytest
from src.audio.control import select_operating_point
from src.audio.features import normalize
from src.inference import folder,base

def test_control_separation():
    assert folder('D03','control')!=folder('D03')
    assert base('D05','control')==base('D04','control')
    assert base('D05','control')!=base('D04')
    assert folder('D01','control')!=folder('D01')
    assert folder('D02','control')!=folder('D02')
    with pytest.raises(ValueError):folder('D01','unregistered')

def test_control_operating_point():
    scores=np.array([.1,.4,.6,.9])
    auc,tau,bal,minimum=select_operating_point(np.array([0,0,1,1]),scores)
    assert np.allclose([auc,tau,bal,minimum],[1,.5,1,1])
    _,_,_,low=select_operating_point(np.array([0,1,0,1]),scores)
    assert low>=.25

def test_control_invariance():
    x=np.arange(5*497,dtype=np.float32).reshape(5,497)
    for transform in ['center','cmvn','contrast','delta']:
        assert np.allclose(normalize(x,{'transform':transform}),normalize(x+123,{'transform':transform}))
