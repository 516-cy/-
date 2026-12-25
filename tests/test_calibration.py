import numpy as np
import pytest
from src.vision.calibrate import spatial_stats,adjust,held_out,validate_pcb
from scripts.audit_archives import describe

def test_heldout_scaling():
    maps=np.stack([np.full((5,5),t,np.float32) for t in [0,1,2,7]])
    loo=held_out(maps)
    assert np.isfinite(loo).all() and np.all(loo>=0) and np.all(loo<1)
    assert np.allclose(loo[-1],adjust(maps[-1],spatial_stats(maps[:-1])))
    assert not np.allclose(loo[-1],adjust(maps[-1],spatial_stats(maps)))
    assert np.all(adjust(np.zeros((5,5)),spatial_stats(maps))==0)
    with pytest.raises(ValueError):held_out(maps[:2])
    assert np.isfinite(spatial_stats(np.zeros_like(maps))).all()

def test_threshold_is_validation_only():
    box={'class':'open','bbox':[0,0,10,10]}
    def row(y,score):
        return dict(ground_truth={'boxes':[box] if y else []},
                    prediction={'boxes':[dict(**box,confidence=score)],'threshold':.25})
    best,curve=validate_pcb([row(True,.52),row(False,.45)])
    assert len(curve)==91 and best['normal_with_fp']==0 and best['recall']==1
    assert .45<best['confidence']<=.52 and curve[20]['normal_with_fp']==1

def test_archive_purpose():
    r=describe('D05','dev_data_pump/pump/train/section_00_source_train_normal_0000_serial_no_000_water.wav',{})
    assert r['purpose']=='archive_only' and r['split']=='reserve'
    assert describe('D04','6_dB_pump/pump/id_06/normal/00000353.wav',{})['purpose']=='extension_test'
    assert describe('D04','6_dB_pump/pump/id_04/normal/00000353.wav',{})['split']=='reserve'
    with pytest.raises(ValueError):describe('D05','dev_data_pump/pump/train/unknown.wav',{})
