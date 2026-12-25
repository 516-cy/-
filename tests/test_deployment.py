import pytest
from scripts import check_deployment as check

pytestmark=pytest.mark.skipif(not (check.ROOT/'Dockerfile').exists(),reason='source-only Compose checks')

def test_service_contract():
    cfg=check.check_config()
    assert len(cfg['mounts'])==6 and len(cfg['local_assets'])>=7
    assert all(item.endswith(':ro') for item in cfg['mounts'][:2])
    assert cfg['published'].startswith('127.0.0.1:')

def test_reject_unexpected_publish_address(tmp_path,monkeypatch):
    raw=(check.ROOT/'compose.yaml').read_text('utf8')
    (tmp_path/'compose.yaml').write_text(raw.replace('127.0.0.1:', '0.0.0.0:'),encoding='utf8')
    monkeypatch.setattr(check,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='loopback'):check.check_config()
