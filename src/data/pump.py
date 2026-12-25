"""Read labels from published audio paths. Never derive ground truth from signal intensity."""
from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, re, zlib
from src.audio.wav import pcm
from src.common import ddir, read, safe_child
from src.data.audit import finish,issue

def label_fields(ds,subpath):
    if ds=='D04':
        m=re.fullmatch(r'(-?6|0)_dB_pump/(?:.*/)?pump/(id_00|id_02|id_04|id_06)/(normal|abnormal)/(\d+)\.wav',subpath)
        if not m: raise ValueError('unknown MIMII Pump filename')
        snr,unit,label,idx=m.groups()
        split={'id_00':'train','id_02':'train','id_04':'val','id_06':'test'}[unit]
        if split!='test' and snr!='6': split='reserve'
        return dict(sample_id=f'D04_{snr}dB_{unit}_{label}_{idx}',unit=unit,condition=snr+' dB',
            label=label,published='MIMII',split=split,group_id=unit,recording_key=f'{unit}/{label}/{idx}')
    m=re.fullmatch(r'dev_data_pump/pump/(source|target)_test/(section_0[012])_\1_test_(anomaly|normal)_(\d+)(?:_.*)?\.wav',subpath)
    if not m: raise ValueError('unknown MIMII DUE dev filename')
    domain,unit,kind,idx=m.groups()
    label='abnormal' if kind=='anomaly' else 'normal'
    return dict(sample_id=f'D05_{unit}_{domain}_{label}_{idx}',unit=unit,condition=domain,
        label=label,published=domain+'_test',split='test',group_id=unit,recording_key=subpath)

def inspect_wav(path,expected=None):
    data=path.read_bytes()
    crc=f'{zlib.crc32(data):08x}'
    if expected and (len(data)!=expected['bytes'] or crc!=expected['crc32']):
        raise ValueError('ZIP member size or CRC mismatch')
    sr,frames=pcm(data)
    n,c=frames.shape
    w=frames.dtype.itemsize
    if n!=160000 or c not in (1,8):
        raise ValueError(f'{sr} Hz / {n} frames / {c} ch outside corpus contract')
    return dict(sample_rate=sr,duration=n/sr,channels=c,bit_depth=w*8,crc32=crc,sha256=hashlib.sha256(data).hexdigest())

def prepare(ds):
    root=ddir(ds)/'raw'
    requests=[]
    issues=[]
    sources=[]
    for f in sorted(root.glob('*/selection.json')):
        meta=read(f)
        sources.append({k:v for k,v in meta.items() if k!='selected'}|{'selected':len(meta['selected'])})
        requests.extend((safe_child(f.parent,item['member']),item) for item in meta['selected'])
    if not requests:
        requests=[(f,None) for f in sorted(root.rglob('*.wav'))]
    def scan(item):
        p,expected=item
        try:
            rel=p.relative_to(root).as_posix()
            r=label_fields(ds,rel)
            info=inspect_wav(p,expected)
            if info['channels']!=(8 if ds=='D04' else 1):raise ValueError('unexpected channel count')
            return dict(**r,**info,source_path=rel)
        except (OSError,ValueError) as e: issue(issues,root,p,e)
    with ThreadPoolExecutor(4) as pool:
        rows=[r for r in pool.map(scan,requests) if r]
    groups=Counter(f"{r['unit']} · {r['condition']} · {r['label']}" for r in rows)
    policy=('按机器分组，6 dB 的 id_00、id_02 训练，id_04 验证。id_06 三档信噪比全部只测。同一编号在不同噪声下仅作分层对照。'
       if ds=='D04' else '仅取 dev_data_pump 的 source_test 和 target_test，按 section 分层。冻结 D04 模型直接迁移，不使用 D05 调参。')
    return finish(ds,rows,sorted(issues,key=lambda r:r['source_path']),policy,
        dict(sources=sources,expected=len(requests),by_condition=dict(sorted(groups.items())),
             subset='预先固定的可复现子集。源文件按成员 CRC32 校验，另保存 SHA-256。未下载完整 ZIP 时不声称已核整包 MD5。'))
