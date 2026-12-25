import numpy as np
from scripts.prepare_isolated import screens
from scripts.check_similarity import transform

def sample(k,split):
    return dict(sample_id=k,split=split,group_id=k)

def test_denies_mirrored_development_but_keeps_different_content():
    x=np.random.default_rng(100).integers(0,255,(3,128,128),dtype=np.uint8)
    source=[sample('train1','train'),sample('train2','train')]
    test=[sample('test','test')]
    pieces={'train1':transform(x[0],5),'train2':x[2],'test':x[0]}
    for name in ['D02','D03']:
        m=screens(name,source,test,pieces,pieces)
        assert len(m)==1 and m[0]['development_id']=='train1'
        assert m[0]['mirror'] and m[0]['matched_id']=='test'
        if name=='D02':assert m[0]['native_mae']==0


def test_mvtec_correlated_but_shifted_brightness_fails_native_criterion():
    x=np.random.default_rng(5).integers(0,220,(128,128),dtype=np.uint8)
    images={'q':x,'t':x+10}
    assert screens('D02',[sample('q','train')],[sample('t','test')],images,images)==[]
    assert len(screens('D03',[sample('q','train')],[sample('t','test')],images,images))==1
