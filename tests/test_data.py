from pathlib import Path
import pytest
from src.common import safe_child
from src.data.audit import assert_disjoint,inspect_image
from src.data.pcb import read_boxes
from src.data.pump import label_fields,inspect_wav

def test_box_map_and_invalid_range(tmp_path):
    p=tmp_path/'a.txt'
    p.write_text('0 1 10 11 1\n20 20 30 30 6\n')
    assert [r['class'] for r in read_boxes(p,32,32)]==['open','pin-hole']
    for l in ['','0 0 8 8 0','0 0 9 44 1','10 10 7 7 3','0 0 10 10 1\n0 0 10 10 1']:
        p.write_text(l)
        with pytest.raises(ValueError): read_boxes(p,32,32)
    with pytest.raises(FileNotFoundError): read_boxes(tmp_path/'missing.txt',32,32)

def test_corrupt_input(tmp_path):
    p=tmp_path/'broken'
    p.write_bytes(b'bad')
    with pytest.raises((OSError,ValueError)):inspect_image(p)
    with pytest.raises(ValueError):inspect_wav(p)

def test_pump_splits_and_domains():
    for u,s in [('00','train'),('02','train'),('04','val'),('06','test')]:
        r=label_fields('D04',f'6_dB_pump/pump/id_{u}/normal/00000100.wav')
        assert r['split']==s and r['group_id']==f'id_{u}' and r['label']=='normal'
    assert label_fields('D04','-6_dB_pump/pump/id_06/abnormal/00000011.wav')['condition']=='-6 dB'
    r=label_fields('D05','dev_data_pump/pump/target_test/section_02_target_test_anomaly_0010.wav')
    assert r['label']=='abnormal' and r['condition']=='target' and r['split']=='test'
    with pytest.raises(ValueError):label_fields('D05','dev_data_pump/pump/target_test/section_02_source_test_normal_0033.wav')

def test_shared_group_or_sha():
    rows=[dict(sample_id=str(i),group_id=i,sha256=i,split=s) for i,s in enumerate(['train','val','test'])]
    assert_disjoint(rows)
    for key in ('group_id','sha256','sample_id'):
        cloned=[dict(r) for r in rows]
        cloned[2][key]=cloned[0][key]
        with pytest.raises(ValueError):assert_disjoint(cloned)

def test_safe_paths(tmp_path):
    assert safe_child(tmp_path,'a/b')==tmp_path/'a'/'b'
    for bad in ['..','../x','.']:
        with pytest.raises(ValueError):safe_child(tmp_path,bad)
