
import numpy as np
import pytest
from PIL import Image
from src.audio.train_mixtures import MIX,select,sample_weights
from src.vision.verifier import combine,crop,scale
from scripts.prepare_mixtures import partition

def test_patch_inputs_and_probabilities():
    f=Image.new('L',(32,32),255)
    x=scale([crop(f,[0,0,20,20]),crop(f,[14,14,18,18])])
    assert x.shape==(2,1,64,64) and x.max()<=1 and x.min()>=-1
    proposals=[dict(confidence=.8),dict(confidence=.7)]
    result=combine(proposals,[[0],[1]])
    assert result[0]['confidence']==.7 and result[1]['confidence']<.2
    assert proposals[0]=={'confidence':.8}
    for invalid in [[1],[np.nan,0],[.5,-.3]]:
        with pytest.raises(ValueError):combine(proposals,invalid)
    with pytest.raises(ValueError):crop(f,[4,2,3,3])

def test_mixture_objective():
    y=np.tile([0,0,1,1],3);k=np.repeat(MIX,4)
    r=select(y,np.tile([.1,.2,.8,.9],3),k)
    assert r['min_auc']==r['mean_bacc']==r['min_bacc']==1 and r['threshold']==.5
    assert select(y,np.full(len(y),.5),k)['min_auc']==.5
    with pytest.raises(ValueError):select(y[:-4],y[:-4],k[:-4])
    items=[dict(unit=u,label=y) for u in ['id_00','id_02'] for y in ['normal','abnormal','normal']]
    assert np.allclose(sample_weights(items),[.75,1.5,.75]*2)

def test_development_ids():
    items=[]
    for i in ['id_00','id_02','id_04','id_06']:
        for k in MIX:
            items.append(dict(unit=i,dataset_id='D04',group_id=i,sample_id=i+k,condition=k,
                     recording_key=i,sha256=i+k,split='test' if i=='id_06' else 'reserve'))
    d=partition(items)
    assert [len(d[k]) for k in ('train','val','test')]==[6,3,3]
    with pytest.raises(ValueError):partition(items[1:])
    items[-1]['sha256']=items[0]['sha256']
    with pytest.raises(ValueError):partition(items)
