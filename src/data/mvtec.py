from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import numpy as np
from src.common import ddir, rank, sha
from src.data.audit import inspect_image, issue, finish

def inspect(path,root):
    category,pub,defect,name = path.relative_to(root).parts
    if pub=='train' and defect!='good': raise ValueError('non-normal train sample')
    mask=None
    info=inspect_image(path)
    area=0
    if defect!='good':
        mask=root/category/'ground_truth'/defect/(path.stem+'_mask.png')
        if not mask.is_file(): raise FileNotFoundError(f'missing mask: {mask.relative_to(root)}')
        with Image.open(mask) as im:
            if im.size!=(info['width'],info['height']): raise ValueError('mask size mismatch')
            gray=np.asarray(im.convert('L'))
            if not ((gray==0)|(gray==255)).all(): raise ValueError('non-binary mask')
            area=int((gray>0).sum())
            if not area: raise ValueError('empty anomaly mask')
    return dict(sample_id=f'D02_{category}_{pub}_{defect}_{path.stem}',source_path=path.relative_to(root).as_posix(),
        split=pub,published=pub,category=category,defect=defect,label='normal' if defect=='good' else 'anomaly',
        mask=mask.relative_to(root).as_posix() if mask else '',mask_sha256=sha(mask) if mask else '',
        area=area,area_fraction=area/(info['width']*info['height']),group_id=info['sha256'],**info)

def prepare():
    root=ddir('D02')/'raw'
    rows,issues=[],[]
    files=sorted([*root.glob('*/train/*/*.png'),*root.glob('*/test/*/*.png')])
    def safe_scan(p):
        try: return inspect(p,root)
        except (ValueError,OSError) as e:
            issue(issues,root,p,e)
    with ThreadPoolExecutor(6) as pool:
        rows=[r for r in pool.map(safe_scan,files) if r]
    masks={r['mask'] for r in rows if r['mask']}
    for p in sorted(root.glob('*/ground_truth/*/*.png')):
        if p.relative_to(root).as_posix() not in masks:issue(issues,root,p,'orphan mask','excluded')
    cats={}
    for cat in sorted({r['category'] for r in rows}):
        sub=[r for r in rows if r['category']==cat]
        tr=sorted([r for r in sub if r['published']=='train'],key=lambda r:rank(r['sample_id']))
        for r in tr[:max(5,round(.1*len(tr)))]: r['split']='val'
        cats[cat]={**dict(Counter(r['split'] for r in sub)),'masks':sum(bool(r['mask']) for r in sub),
                   'test_types':dict(Counter(r['defect'] for r in sub if r['split']=='test'))}
    return finish('D02',rows,sorted(issues,key=lambda r:r['source_path']),
        '保留官方 test。仅从各品类 train/good 按固定哈希顺序留出约 10% 正常图校准阈值，其余正常图建立记忆库。原始文件无实体流水号，按文件内容去重。',
        {'categories':cats,'masks':len(masks),'mask_check':'每张异常图一张同尺寸非空二值掩膜。正常图按数据集约定为空区域。'})
