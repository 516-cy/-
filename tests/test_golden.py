import pytest
from src.evaluation import golden,review
from src.common import dump,write_lines,sha,read,save_text,lines

def test_candidate_and_publication_are_distinct(tmp_path,monkeypatch):
    # Temporary isolated metadata with no labels from the delivered corpus.
    p=tmp_path/'dummy.txt';p.write_text('test-fixture')
    g=tmp_path/'gold'
    monkeypatch.setattr(review,'GOLD',g)
    monkeypatch.setattr(review,'real_path',lambda s:tmp_path/s)
    items=[dict(case_id='fixture'+str(i),dataset_id='D03',scenario='GT08',input_path=p.name,sha256=sha(p),
                ground_truth={'label':'OK'},audit_sample=(i==0)) for i in range(2)]
    write_lines(g/'manifest.jsonl',items)
    dump(g/'versions/v1.0-rc1.json',{'sha256':sha(g/'manifest.jsonl')})
    save_text(g/'versions/changelog.md','fixture')
    with pytest.raises(ValueError):review.publish()
    with pytest.raises(ValueError):review.decide('fixture0','approved','', 'unit test',True)
    review.decide('fixture0','approved','TEST_ONLY','unit test',True)
    with pytest.raises(ValueError):review.publish()
    review.decide('fixture1','approved','TEST_ONLY','unit test',True)
    assert review.publish()['status']=='published'
    assert all(r['review_status']=='human_verified' for r in lines(g/'versions/v1.0.jsonl'))
    assert not (g/'versions/v1.0-rc1.json').samefile(g/'versions/v1.0.json')
    with pytest.raises(ValueError):review.decide('fixture0','rejected','TEST_ONLY','unit test',True)

def test_stratified_audit():
    sample=[dict(case_id=str(i),dataset_id='D01',scenario='GT01' if i<17 else 'GT02') for i in range(50)]
    selection=golden.stratified_review(sample)
    assert len(selection)>=10 and selection==golden.stratified_review(sample[::-1])
    assert len(selection&{str(i) for i in range(17)})==4

def test_no_train_input():
    with pytest.raises(ValueError):golden.choose('D03',[{'split':'train'}])
