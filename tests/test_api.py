"""Integration tests against immutable candidate assets, with isolated temporary writes."""
from __future__ import annotations
from pathlib import Path
import time
import pytest
from fastapi.testclient import TestClient
from src.api import app as server, state
from src.evaluation import runner
from src.common import HOME,GOLD,MODELS,read,lines,real_path

@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(state,'DB',tmp_path/'state.sqlite3')
    monkeypatch.setattr(runner,'RUNS',tmp_path/'runs')
    monkeypatch.setattr(state,'RUNS',tmp_path/'runs')
    with TestClient(server.app) as c:yield c

def test_health_and_reject(client):
    assert client.get('/favicon.ico').headers['content-type'].startswith('image/svg+xml')
    assert client.get('/api/health').json()['service']=='industrial-qc-mvp'
    assert client.post('/api/tasks',json={'dataset_id':'D01'}).status_code==422
    res=client.post('/api/tasks',json={'dataset_id':'D01','model_version':'not-registered'})
    assert res.status_code==404
    assert client.get('/api/tasks').json()==[]
    assert client.post('/api/tasks',json={},headers={'origin':'https://example.invalid'}).status_code==403
    assert client.get('/api/runs/arbitrary').status_code==422

requires_data=pytest.mark.skipif(not (GOLD/'manifest.jsonl').exists() or not (MODELS/'D04/model.json').exists(),reason='local asset pack required')

@requires_data
def test_batch_results_and_export(client):
    d=client.get('/api/datasets/D03').json()
    cases=client.get('/api/cases?dataset_id=D03').json()['items']
    selection=[r['case_id'] for r in [cases[0],cases[-1]]]
    body={'dataset_id':'D03','model_version':d['models']['baseline']['model_version'],'case_ids':selection}
    result=client.post('/api/tasks',json=body)
    assert result.status_code==202,result.text
    key=result.json()['task_id']
    for _ in range(300):
        row=client.get('/api/tasks/'+key).json()
        if row['status'] not in ('running','queued'):break
        time.sleep(.1)
    assert row['status']=='completed' and row['done']==2
    assert client.get('/api/runs/'+key).json()['meta']['succeeded']==2
    assert client.get('/api/runs/'+key+'/files/report.html').status_code==200
    assert client.post('/api/runs/'+key+'/recompute').json()['ok']
    assert client.get('/api/runs/'+key+'/cases/'+selection[0]).json()['record']['case_id']==selection[0]
    assert client.get('/api/runs/'+key+'/files/illegal.txt').status_code==404

@requires_data
def test_review_and_controls(client):
    overview=client.get('/api/overview')
    assert overview.status_code==200
    assert len(overview.json()['datasets'])==5
    if not overview.json()['review']['published'] and overview.json()['review']['pending']>0:
        assert client.post('/api/review/publish').status_code==422
        assert client.get('/api/cases?dataset_id=D03&scope=formal').status_code==422
    assert client.post('/api/tasks',json={'dataset_id':'D04','model_version':'bogus','scope':'test'}).status_code==404
    assert client.get('/api/diagnostics').json()['events'][0]['action']=='model.missing'
