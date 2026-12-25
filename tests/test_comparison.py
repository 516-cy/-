from pathlib import Path
import pytest
from src.evaluation.compare import paired_counts,compare
from src.evaluation.runner import inputs,baseline,run_path
from src.common import HOME,read

def test_changes_are_counted_per_case():
    def item(*problems):return {'label':'OK','problems':list(problems)}
    a={'k':item('a','b'),'l':item(),'m':item('x'),'n':item()}
    b={'k':item(),'l':item('a'),'m':item('y'),'n':item()}
    assert paired_counts(a,b)=={'fixed':['k'],'new':['l'],'both':['m'],'clean':['n']}
    with pytest.raises(ValueError):paired_counts(a,{})
    b['k']['label']='NG'
    with pytest.raises(ValueError):paired_counts(a,b)

def test_unsupported_extension():
    with pytest.raises(ValueError):inputs('D03','extended')

def test_compare_installed_assets():
    test=baseline()
    ctrl=HOME/'experiments/controls.json'
    if 'candidate' not in test or not ctrl.is_file():pytest.skip('no data')
    if not run_path(test['candidate']['D04']).exists():pytest.skip('external assets needed')
    for ds,c in read(ctrl)['candidate'].items():
        paired=compare(test['candidate'][ds],c)
        v=paired['counts']
        assert v['fixed']+v['both']==paired['first']['bad_count']
        assert v['new']+v['both']==paired['second']['bad_count']
        assert sum(v.values())==paired['n']
        assert paired['dataset']==ds
    with pytest.raises(ValueError):compare(test['candidate']['D04'],test['candidate']['D01'])
    with pytest.raises(ValueError):compare(test['candidate']['D04'],test['candidate']['D04'])
