
"""Keep numeric request types and replay state explicit, including on offline copies."""
import pytest
from pydantic import ValidationError
from src.api.schemas import Job
from src.common import dump
from src.evaluation import runner

@pytest.mark.parametrize('value',[True,False,'0.5',None,[],{},float('nan'),float('inf')])
def test_job_disallows_implicit_parameters(value):
    with pytest.raises(ValidationError):
        Job(dataset_id='D04',model_version='test',parameters={'threshold':value})

@pytest.mark.parametrize('value',[0,1,.25])
def test_job_accepts_numeric_parameters(value):
    spec=Job(dataset_id='D04',model_version='test',parameters={'threshold':value})
    assert spec.parameters['threshold']==value

@pytest.mark.parametrize('state',['running','failed','queued'])
def test_recompute_requires_completed_evidence(tmp_path,monkeypatch,state):
    monkeypatch.setattr(runner,'RUNS',tmp_path)
    key='D01-261224-000000-000000'
    dump(tmp_path/key/'run.json',{'run_id':key,'status':state,'metrics':{}})
    with pytest.raises(ValueError,match='任务状态和日志'):
        runner.recompute(key)
