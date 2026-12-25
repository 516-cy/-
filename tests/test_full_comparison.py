
"""A new build may have different timing, but a changed decision must not go unnoticed."""
from pathlib import Path
from zipfile import ZipFile
import pytest
from scripts.compare_full import scan_cases,signature,save_zip
from src.common import dump,write_lines,sha

def rec(t=10,score=.3,label='normal',case='case-A',artifacts=None):
    return dict(case_id=case,sha256='input-file',ground_truth={'label':'normal'},
          prediction={'score':score,'elapsed_ms':t,'label':label},artifacts=artifacts or {},assessment={'problems':[]})

def test_detects_output_differences_and_rejects_other_data(tmp_path):
    a=tmp_path/'A';b=tmp_path/'B';m={'succeeded':1}
    write_lines(a/'predictions.jsonl',[rec()])
    def check(row):
        write_lines(b/'predictions.jsonl',[row])
        return scan_cases(a,b,m,m,('baseline','test','D04'),[],[])
    assert check(rec(t=11))['output_changes']==0
    drift=check(rec(score=.65,label='abnormal'))
    assert drift['decision_changes']==1 and drift['output_changes']==1
    assert drift['max_score_delta']==pytest.approx(.35)
    with pytest.raises(ValueError,match='case changed'):check(rec(case='case-B'))

def test_overlay_map_requires_real_assets(tmp_path):
    a=tmp_path/'A';b=tmp_path/'B';m={'succeeded':1}
    for folder in [a,b]:
        data=folder/'maps'/'case-A.npz'
        data.parent.mkdir(parents=True)
        data.write_bytes(b'Unit test payload')
        write_lines(folder/'predictions.jsonl',[rec(artifacts=dict(maps='maps/case-A.npz',maps_sha256=sha(data)))])
    overlay=[]
    scan_cases(a,b,m,m,('baseline','test','D02'),[],overlay)
    assert overlay[0][2]==a/'maps'/'case-A.npz'
    out=tmp_path/'evidence';out.mkdir();(out/'artifacts.csv').write_text('example',encoding='utf8')
    assert save_zip(b,out,[b/'predictions.jsonl'],overlay)==sha(out/'independent_results.zip')
    with ZipFile(out/'independent_results.zip') as z:
        assert set(z.namelist())=={'artifacts.csv','predictions.jsonl','SHA256SUMS.txt'}
    (a/'maps'/'case-A.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='after recording'):scan_cases(a,b,m,m,('baseline','test','D02'),[],overlay)

def test_only_timing_is_removed_from_calibration(tmp_path):
    def check(seconds,tau):
        dest=tmp_path/'test.json'
        dump(dest,{'part':{'seconds':seconds,'threshold':tau}})
        return signature(dest)
    assert check(5,.7)==check(10,.7)!=check(10,.71)
