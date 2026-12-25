"""Boundary and data-integrity checks for the read-only diagnosis."""
import numpy as np
import pytest
from scripts.paired_probes import nearby,patch_error,check_channels,scores,visible,channel_summary

def test_uses_same_class_only_when_requested():
    q={'class':'a','bbox':[1,1,3,5]}
    boxes=[{'class':'b','bbox':[1,1,3,5]}, {'class':'a','bbox':[1,1,2,5]}]
    assert nearby(q,boxes)==(1.,0)
    assert nearby(q,boxes,True)==(.5,1)
    assert nearby(q,[],True)==(0.,None)

def test_pixel_region_and_cutoff():
    pixels=np.arange(16).reshape(4,4)
    assert patch_error(pixels,[-.2,2.2,1.4,12.])==10.5
    with pytest.raises(ValueError):patch_error(pixels,[0,5,5,7])
    row={'prediction':{'threshold':.3,'boxes':[{'confidence':.3},{'confidence':.29999}]}}
    assert visible(row)==[{'confidence':.3}]

def test_validates_channel_zero_decisions_and_count():
    assert check_channels([.8]*8,.8,.8)==0
    for a in [[.8]*7,[.8]*7+[np.nan],[.7]*8,[.799999999]*8]:
        with pytest.raises(ValueError):check_channels(a,.8,.8)
    with pytest.raises(ValueError):channel_summary([])

def test_rejects_wrong_wave_shape():
    import io,wave
    stream=io.BytesIO()
    with wave.open(stream,'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(b'\x00\x00'*160000)
    with pytest.raises(ValueError,match='8 simultaneous'):scores(stream.getvalue(),{})
