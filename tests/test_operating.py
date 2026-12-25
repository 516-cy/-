
import pytest
from scripts.operating_points import focus,matched

def test_equal_threshold_and_stable_greedy_matching():
    b=dict(bbox=[0,0,10,10],**{'class':'spur'})
    p=dict(ground_truth={'boxes':[b]},prediction={'boxes':[dict(b,confidence=.5),dict(b,confidence=.5)]})
    n=dict(ground_truth={'boxes':[]},prediction={'boxes':[dict(b,confidence=.6),dict(b,confidence=.4)]})
    calc=focus('D01',[p,n])
    assert [calc(.5)[k] for k in ['tp','fp','fn','alarm','neg']]==[1,2,0,1,1]
    assert [calc(.6)[k] for k in ['tp','fp','fn','alarm','neg']]==[0,1,1,1,1]
    assert calc(.61)['precision'] is None and calc(.61)['alarm_rate']==0

def test_classification_replay_is_grounded_in_scores():
    r=dict(case_id='A',sha256='sha',ground_truth={'label':'normal'},
          prediction=dict(threshold=.5,score=.5,label='abnormal'))
    counts=focus('D04',[r])
    assert counts(.5)['alarm_rate']==1 and counts(.51)['alarm_rate']==0
    assert matched(r,r,'D04')==0
    with pytest.raises(ValueError):matched(r,dict(r,prediction=dict(r['prediction'],label='normal')),'D04')
    with pytest.raises(ValueError):matched(r,dict(r,sha256='other'),'D04')
    with pytest.raises(ValueError):focus('D04',[dict(r,prediction=dict(score=float('nan')))])
