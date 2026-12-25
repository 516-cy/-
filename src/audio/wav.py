"""Strict, dependency-free 16-bit RIFF PCM reader, including WAVE_FORMAT_EXTENSIBLE."""
from __future__ import annotations
from pathlib import Path
import io, struct, wave
import numpy as np

PCM_GUID=bytes.fromhex('0100000000001000800000aa00389b71')

def pcm(data:bytes):
    if len(data)<44 or data[:4]!=b'RIFF' or data[8:12]!=b'WAVE':raise ValueError('不是 RIFF WAV 文件')
    end=8+struct.unpack_from('<I',data,4)[0]
    if end>len(data) or end<44:raise ValueError('WAV 文件长度异常')
    fmt=None
    samples=None
    pos=12
    while pos+8<=end:
        kind,n=struct.unpack_from('<4sI',data,pos)
        pos+=8
        if pos+n>end:raise ValueError('WAV 数据截断')
        if kind==b'fmt ':
            if n<16 or fmt is not None:raise ValueError('WAV 格式块异常')
            tag,ch,sr,byte_rate,align,bits=struct.unpack_from('<HHIIHH',data,pos)
            if tag==0xfffe:
                if n<40 or struct.unpack_from('<H',data,pos+16)[0]<22 or data[pos+24:pos+40]!=PCM_GUID:
                    raise ValueError('仅支持扩展 PCM 格式')
                if struct.unpack_from('<H',data,pos+18)[0] not in (0,16):raise ValueError('PCM 有效位数异常')
            elif tag!=1:raise ValueError('仅支持无压缩 PCM 格式')
            if bits!=16 or not 1<=ch<=8 or sr!=16000 or align!=2*ch or byte_rate!=sr*align:
                raise ValueError('需 16 kHz / 16 bit PCM，声道数 1–8')
            fmt=(sr,ch)
        if kind==b'data':
            if samples is not None:raise ValueError('WAV 存在多个数据段')
            samples=memoryview(data)[pos:pos+n]
        pos+=n+(n%2)
    if not fmt or samples is None or not len(samples): raise ValueError('WAV 数据缺失')
    sr,ch=fmt
    if len(samples)%(ch*2): raise ValueError('PCM 帧不完整')
    return sr,np.frombuffer(samples,dtype='<i2').reshape(-1,ch)

def read_first(path):
    sr,w=pcm(Path(path).read_bytes())
    if w.shape[0]!=sr*10: raise ValueError('基线输入要求时长为 10 秒')
    return w[:,0].astype(np.float32)/32768.0

def preview(path):
    sr,w=pcm(Path(path).read_bytes())
    out=io.BytesIO()
    with wave.open(out,'wb') as f:
        f.setnchannels(1);f.setframerate(sr);f.setsampwidth(2)
        f.writeframes(w[:,0].tobytes())
    return out.getvalue()
