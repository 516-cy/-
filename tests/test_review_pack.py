"""No review history is written to the installed data pack."""
import csv
import hashlib
import io
import json
from zipfile import ZipFile
import pytest
from src.evaluation import review,review_pack
from src.common import dump,write_lines,sha,save_text

@pytest.fixture
def temp_review(tmp_path,monkeypatch):
    sample=tmp_path/'input.txt'
    sample.write_text('only used in a test')
    g=tmp_path/'review-test'
    monkeypatch.setattr(review,'GOLD',g)
    monkeypatch.setattr(review,'real_path',lambda s:tmp_path/s)
    items=[dict(case_id='x'+str(i),dataset_id='D03',scenario='GT08',input_path=sample.name,
                sha256=sha(sample),ground_truth={'label':'OK'},audit_sample=i==0) for i in range(2)]
    write_lines(g/'manifest.jsonl',items)
    dump(g/'versions/v1.0-rc1.json',{'sha256':sha(g/'manifest.jsonl')})
    save_text(g/'versions/changelog.md','test')
    return g

def test_unsigned_export_is_not_a_publication(temp_review):
    with ZipFile(io.BytesIO(review_pack.make_pack([]))) as z:
        stat=json.loads(z.read('status.json'))
        assert stat['pending']==2 and not stat['published']
        assert stat['audit_first_pass_rate'] is None and stat['audit_pass_rate'] is None
        assert len(z.read('history.jsonl'))==0 and 'versions/v1.0.json' not in z.namelist()
        for line in z.read('SHA256SUMS.txt').decode().splitlines():
            digest,name=line.split('  ',1)
            assert digest==hashlib.sha256(z.read(name)).hexdigest()
        assert z.testzip() is None
    assert not (temp_review/'review/events.jsonl').exists()

def test_revisions_include_first_vote_and_last_vote(temp_review):
    review.decide('x0','rejected','TEST_ONLY','test first decision',True)
    review.decide('x0','approved','TEST_ONLY','test second decision',True)
    review.decide('x1','approved','TEST_ONLY','test',True)
    review.publish()
    with ZipFile(io.BytesIO(review_pack.make_pack([]))) as z:
        stat=json.loads(z.read('status.json'))
        assert stat['events']==3 and stat['published']
        assert stat['audit_first_pass_rate']==0 and stat['audit_pass_rate']==1
        assert 'versions/v1.0.jsonl' in z.namelist()
        audit=list(csv.DictReader(io.StringIO(z.read('audit.csv').decode('utf-8-sig'))))
        assert len(audit)==1 and audit[0]['first_decision']=='rejected'
    save_text(temp_review/'versions/v1.0.jsonl','test')
    with pytest.raises(ValueError):review_pack.make_pack([])

def test_badcase_export_includes_original_diagnostic(temp_review,monkeypatch):
    outputs=temp_review/'test-run'
    monkeypatch.setattr(review_pack,'run_path',lambda s:outputs)
    dump(outputs/'run.json',{'run_id':'test-run'})
    dump(outputs/'badcases/error1.json',{'case_id':'error1','diagnostic':'observation'})
    reviews=[dict(seq=1,run_id='test-run',case_id='error1',reviewer='TEST_ONLY',conclusion='test',at='test')]
    with ZipFile(io.BytesIO(review_pack.make_pack(reviews))) as z:
        assert json.loads(z.read('status.json'))['reviewed_errors']==1
        assert json.loads(z.read('badcases/test-run/error1.json'))['diagnostic']=='observation'
        assert 'TEST_ONLY' in z.read('human_conclusions.csv').decode('utf-8-sig')
