
import hashlib
from pathlib import Path
import yaml
import pytest
from scripts.verify_package import verify
from src.common import ROOT

def test_compose_uses_bound_assets_and_local_port():
    data=yaml.safe_load((ROOT/'compose.yaml').read_text(encoding='utf8'))
    service=data['services']['workbench']
    assert all(port.startswith('127.0.0.1:') for port in service['ports'])
    assert './datasets:/app/datasets:ro' in service['volumes']
    assert './models:/app/models:ro' in service['volumes']
    assert set(['./runtime:/app/runtime','./experiments:/app/experiments'])<=set(service['volumes'])
    assert '127.0.0.1:8765/api/health' in service['healthcheck']['test'][-1]
    assert 'COPY . ' not in (ROOT/'Dockerfile').read_text(encoding='utf8')

def test_manifest_detects_changes_and_missing_file(tmp_path):
    path=tmp_path/'test'
    path.write_bytes(b'abc')
    catalog=tmp_path/'SHA256SUMS.txt'
    value=hashlib.sha256(b'abc').hexdigest()+'  test\n'
    catalog.write_text(value)
    assert verify(tmp_path)['ok']
    path.write_bytes(b'x')
    assert not verify(tmp_path)['ok']
    path.unlink()
    assert verify(tmp_path)['invalid_or_missing']==['test']
    catalog.write_text(value+value)
    with pytest.raises(ValueError):verify(tmp_path)
