
"""Sign-off tests only ever write to pytest-owned files. No real approval is asserted."""
import csv,io,json,zipfile
import pytest
from fastapi.testclient import TestClient
from src.api import app as service,state
from src.common import sha,write_lines,dump
from src.evaluation import review,checklist

@pytest.fixture
def desk(tmp_path,monkeypatch):
    monkeypatch.setattr(state,'DB',tmp_path/'empty.sqlite3')
    monkeypatch.setattr(state,'RUNS',tmp_path/'runs')
    monkeypatch.setattr(review,'GOLD',tmp_path/'candidate')
    monkeypatch.setattr(review,'real_path',lambda n:tmp_path/n)
    monkeypatch.setattr(checklist,'HOME',tmp_path)
    monkeypatch.setattr(checklist,'revision',lambda:'a'*40)
    src=tmp_path/'dummy'
    src.write_bytes(b'test-only')
    rows=[dict(case_id=str(i),dataset_id='D03',input_path=src.name,scenario='GT08',sha256=sha(src),
               ground_truth={'label':'OK'},audit_sample=(i==0)) for i in range(2)]
    write_lines(review.GOLD/'manifest.jsonl',rows)
    dump(review.GOLD/'versions/v1.0-rc1.json',dict(sha256=sha(review.GOLD/'manifest.jsonl')))
    with TestClient(service.app) as c:yield c

URL='/api/review/checklist'
VOTE=dict(reviewer='TEST_ONLY',decision='approved',evidence='TEST_FIXTURE_PATH',
          notes='automated test in a temporary folder',acknowledged=True,modified=False)

def read_view(c):
    r=c.get(URL)
    assert r.status_code==200
    return r.json()

def get_pack(c):
    r=c.get('/api/review/archive.zip')
    assert r.status_code==200
    return zipfile.ZipFile(io.BytesIO(r.content))

def test_unsigned_and_invalid(desk):
    data=read_view(desk)
    assert data['total']==7 and data['approved']==data['events']==0 and data['examples']==[]
    for change in [dict(acknowledged=False),dict(acknowledged=1),dict(modified=True),dict(prior='not empty'),
                   dict(notes=' '),dict(reviewer=' '),dict(evidence='=formula'),dict(decision='other')]:
        assert desk.post(URL+'/AI01',json=VOTE|change).status_code==422
    assert desk.post(URL+'/AI99',json=VOTE).status_code==404
    for topic in ('AI03','AI03B'):
        assert desk.post(URL+'/'+topic,json=VOTE).status_code==422
    with get_pack(desk) as z:
        assert z.read('ai_history.jsonl')==b''
        assert json.loads(z.read('status.json'))['ai_events']==0
        assert z.testzip() is None

def test_history_keeps_all_and_rechecks_after_commit(desk,monkeypatch):
    for flag in ('returned','approved'):
        r=desk.post(URL+'/AI01',json=VOTE|dict(modified=True,prior='old',updated='new',decision=flag))
        assert r.status_code==201
    state_now=read_view(desk)
    assert state_now['approved']==1 and state_now['events']==2 and state_now['candidate']['approved']==0
    with get_pack(desk) as z:
        logs=[json.loads(s) for s in z.read('ai_history.jsonl').splitlines()]
        assert [i['decision'] for i in logs]==['returned','approved']
        assert all(r['prior']=='old' and r['updated']=='new' for r in logs)
        table=list(csv.DictReader(io.StringIO(z.read('ai_latest.csv').decode('utf-8-sig'))))
        assert len(table)==7 and table[0]['decision']=='approved' and table[1]['decision']==''
    monkeypatch.setattr(checklist,'revision',lambda:'b'*40)
    assert read_view(desk)['items'][0]['status']=='recheck'
    assert read_view(desk)['approved']==0

def test_audit_and_all_cohorts_are_separate(desk):
    assert desk.post(URL+'/AI03',json=VOTE|dict(decision='returned')).status_code==201
    review.decide('0','approved','TEST_ONLY','temporary unit test',True)
    assert desk.post(URL+'/AI03',json=VOTE).status_code==201
    assert desk.post(URL+'/AI03B',json=VOTE).status_code==422
    review.decide('1','approved','TEST_ONLY','temporary unit test',True)
    assert read_view(desk)['approved']==1
    assert desk.post(URL+'/AI03B',json=VOTE).status_code==201
    assert read_view(desk)['approved']==2
    review.decide('0','rejected','TEST_ONLY','temporary unit test',True)
    assert read_view(desk)['approved']==0
    assert not review.summary()['published']
