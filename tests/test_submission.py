import hashlib
import pytest
from scripts.verify_submission import check

def record(name,raw=b'proof'):
    return hashlib.sha256(raw).hexdigest()+'  '+name+'\n'

def test_manifest_non_ascii_and_new_personal_records(tmp_path):
    p=tmp_path/'结果 02.html'
    p.write_bytes(b'proof')
    (tmp_path/'SHA256SUMS.txt').write_text(record(p.name),encoding='utf-8-sig')
    (tmp_path/'later.json').write_text('new')
    before=check(tmp_path)
    assert before['ok'] and before['files']==1 and before['bytes']==5
    p.write_bytes(b'edit')
    assert check(tmp_path)['changed']==[p.name] and p.read_bytes()==b'edit'
    p.unlink()
    assert check(tmp_path)['missing']==[p.name]

@pytest.mark.parametrize('lines',[
    record('QC/src/a')+record('QC/src/A'),record('../file'),record('C:/elsewhere'),
    record('QC/../../one'),record('/absolute'),record('x')+'bad',record('SHA256SUMS.txt'),''])
def test_malformed_or_ambiguous_inventory(tmp_path,lines):
    (tmp_path/'SHA256SUMS.txt').write_text(lines,encoding='utf8')
    with pytest.raises(ValueError):check(tmp_path)
