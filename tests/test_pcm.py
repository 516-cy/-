import io,wave,struct
import numpy as np
import pytest
from src.audio.wav import pcm,PCM_GUID,preview,read_first
from src.audio.features import logmel,filters

def fixture(ch=8,ext=True):
    fmt=struct.pack('<HHIIHH',65534 if ext else 1,ch,16000,32000*ch,2*ch,16)
    if ext:fmt+=struct.pack('<HHI',22,16,0)+PCM_GUID
    data=np.zeros((160000,ch),'<i2')
    data[0,0]=1024
    body=b'WAVEfmt '+struct.pack('<I',len(fmt))+fmt+b'data'+struct.pack('<I',data.nbytes)+data.tobytes()
    return b'RIFF'+struct.pack('<I',len(body))+body

def test_raw_extensible_and_mono(tmp_path):
    for ch,ext in [(1,False),(8,True)]:
        raw=fixture(ch,ext)
        sr,x=pcm(raw)
        assert sr==16000 and x.shape==(160000,ch)
        p=tmp_path/'s.wav';p.write_bytes(raw)
        y=read_first(p)
        assert y[0]==.03125
        assert logmel(y).shape==(64,497)
        with wave.open(io.BytesIO(preview(p))) as f:
            assert f.getnchannels()==1 and f.getnframes()==160000
        with pytest.raises(ValueError):pcm(raw[:-2])
    assert np.allclose(filters().sum(1),1)
    with pytest.raises(ValueError): pcm(fixture().replace(PCM_GUID,bytes(16)))
