
import pytest
from scripts.run_extended import grouped,score_table,bootstrap,CONDITIONS

def small():
    for n in range(8):
        y='abnormal' if n%2 else 'normal'
        for snr in CONDITIONS:
            yield dict(baseline_member=n<4,ground_truth=dict(recording_key=str(n),unit='id_06',condition=snr,label=y),
                    prediction=dict(label=y,score=.75 if n%2 else .05))

def test_cluster_bootstrap():
    a=grouped(list(small()))
    results=bootstrap(a,a,12)
    assert len(results)==24
    for r in results:
        assert r['value']==r['p025']==r['p975']==(0 if r['method']=='control_minus_baseline' else 1)
    table=score_table(list(small()),'baseline')
    assert len(table)==12 and table[0]['n']==24 and table[0]['distinct_keys']==8
    assert table[4]['n']==table[8]['n']==12

def test_mixes_cannot_leak_or_drift():
    items=list(small())
    with pytest.raises(ValueError):grouped(items[:-1])
    with pytest.raises(ValueError):grouped(items+[items[0]])
    items[0]['ground_truth']['unit']='id_00'
    with pytest.raises(ValueError):grouped(items)
    items=list(small())
    items[0]['baseline_member']=False
    with pytest.raises(ValueError):grouped(items)
