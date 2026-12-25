import numpy as np
import pytest
from src.evaluation.metrics import *

def test_auc_tie_and_undefined():
    assert rank_metrics([1,0],[.8,.8])=={'auroc':.5,'auprc':.5}
    assert rank_metrics([1,1],[.2,.9])['auroc'] is None
    assert rank_metrics([0,0,1,1],[.1,.4,.35,.8])['auroc']==.75
    assert rank_metrics([0,0,1,1],[.1,.4,.35,.8])['auprc']==pytest.approx(5/6)
    with pytest.raises(ValueError):rank_metrics([1,0],[1.,np.nan])

def test_object_metrics_confusion_duplicate_and_miss():
    def box(cls,x,score):return {'bbox':[x,0,x+10,10],'class':cls,'confidence':score}
    row={'ground_truth':{'boxes':[box('open',0,1),box('short',50,1)]},
         'prediction':{'threshold':.25,'boxes':[box('open',0,.9),box('open',1,.8),box('spur',50,.5),box('short',50,.1)]}}
    d=detection_details(row)
    assert d['tp']==1 and d['fp']==2 and d['fn']==1 and d['unmatched_gt']==[1]
    assert [e['status'] for e in d['matches']]==['tp','duplicate','confusion']
    result=detection([row])
    assert result['map50']==1 and result['f1']==.4
    assert result['by_size']['small']['recall']==.5
    assert average_precision([(.9,0),(.85,1),(.7,1)],2)==pytest.approx(2/3)
    assert rectangles_iou([0,0,3,3],[1,0,4,3])==.5

def test_components_and_pro():
    mask=np.array([[1,0,1,0,0],[0,1,0,0,1],[0,0,0,0,1]],bool)
    labels,n=components(mask)
    assert n==2 and labels[0,0]==labels[0,2] and labels[0,0]!=labels[2,4]
    good=np.array([0.,0.,1.,1.])
    bg=np.array([1.,1.,0.,0.])
    assert histogram_auc(good,bg)==1 and histogram_auc(bg,good)==0
    assert histogram_auc(bg,bg)==.5
    assert pro_auc(good,bg,2)==pytest.approx(1.)
    assert pro_auc(bg,good,2)==0
    assert pro_auc(bg,bg,2)==pytest.approx(.15)

def test_loc_bad_and_missing_label():
    gt={'label':'anomaly'}
    r={'ground_truth':gt,'prediction':{'label':'anomaly','pixel_threshold':.4}}
    mask=np.eye(8,dtype=bool)
    d=per_case('D02',r,(~mask).astype(float),mask)
    assert d['problems']==['定位不准'] and d['mask_iou']==0. and d['pixel_auroc']==0
    assert per_case('D02',r,mask.astype(float),mask)['problems']==[]
    assert not per_case('D03',{})['evaluable']
