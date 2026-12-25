from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from src.common import ddir,rank
from src.data.audit import inspect_image,issue,finish

def inspect(path,root):
    sub=path.relative_to(root).parts
    aux=sub[0]=='casting_512x512'
    label={'def_front':'NG','ok_front':'OK'}[sub[-2]]
    expected='NG' if 'cast_def_' in path.stem else 'OK' if 'cast_ok_' in path.stem else None
    if expected and expected!=label: raise ValueError('filename and folder conflict')
    pub='aux' if aux else sub[-3]
    if pub not in ('train','test','aux'):raise ValueError('unknown split')
    meta=inspect_image(path)
    with Image.open(path) as im:
        a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS))
    dh=np.packbits(a[:,1:]>a[:,:-1]).tobytes().hex()
    return dict(sample_id=f'D03_{pub}_{label}_{path.stem}',source_path=path.relative_to(root).as_posix(),
        published=pub,split=pub,label=label,label_source=sub[-2],folder_only=expected is None,
        dhash=dh,group_id=meta['sha256'],reason='',**meta)

def cluster(rows,issues,root):
    # Candidate search using four 16-bit blocks. Distance <= 3 implies a shared block.
    # Take connected components so chains cannot span train / val / test.
    parent=list(range(len(rows)))
    def find(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    buckets=defaultdict(list)
    h=[int(r['dhash'],16) for r in rows]
    pair_counts=Counter()
    for i,r in enumerate(rows):
        seen=set()
        for b in range(4):
            key=(b,(h[i]>>(b*16))&65535)
            for j in buckets[key]:
                if j in seen:continue
                seen.add(j)
                d=(h[i]^h[j]).bit_count()
                if d<=1:
                    parent[find(j)]=find(i)
                    pair_counts[d]+=1
            buckets[key].append(i)
    clusters=defaultdict(list)
    for i,r in enumerate(rows):clusters[find(i)].append(r)
    for group in clusters.values():
        gid=min(r['sha256'] for r in group)
        test=[r for r in group if r['published']=='test']
        mixed=len(set(r['label'] for r in group))>1
        for r in group:
            r['group_id']=gid
            if r['published']=='test':
                r['similar_train']=any(x['published']=='train' for x in group)
                continue
            if test or mixed:
                r['split']='reserve'
                reason='mixed_label_cluster'
                if test: reason='perceptual_neighbor_of_test'
                if any(x['sha256']==r['sha256'] for x in test): reason='sha256_duplicate_of_test'
                r['reason']=reason
                issue(issues,root,r['source_path'],reason,'reserve')
    for label in ['OK','NG']:
        eligible=[r for r in rows if r['label']==label and r['split']=='train']
        target=round(len(eligible)*.1)
        count=0
        for gid in sorted({r['group_id'] for r in eligible},key=rank):
            if count>=target:break
            for r in eligible:
                if r['group_id']==gid:r['split']='val';count+=1
    return dict(sorted(pair_counts.items()))

def prepare():
    root=ddir('D03')/'raw'
    issues=[]
    def check(p):
        try:return inspect(p,root)
        except (OSError,ValueError,KeyError) as ex: issue(issues,root,p,ex)
    with ThreadPoolExecutor(6) as pool:
        all_rows=[r for r in pool.map(check,sorted(root.rglob('*.jpeg'))) if r]
    rows=[r for r in all_rows if r['published']!='aux']
    aux=[r for r in all_rows if r['published']=='aux']
    distances=cluster(rows,issues,root)
    extra=dict(primary=len(rows),auxiliary=len(aux),aux_labels=dict(Counter(r['label'] for r in aux)),
               folder_only=sum(r['folder_only'] for r in rows),near_pairs_by_hamming=distances,
               withheld=dict(Counter(r['reason'] for r in rows if r['reason'])),
               annotation='def_front → NG，ok_front → OK。官方标签只覆盖图像级二分类，未提供严重度和像素定位。')
    return finish('D03',rows+aux,sorted(issues,key=lambda r:r['source_path']),
        '仅用 300×300 版训练与测试。保留官方测试，SHA-256 重复、64 位 dHash 汉明距离 ≤1 的关联训练图及混合标签簇隔离。按连通簇分层留出约 10% 验证。512 版仅盘点。无零件流水号，相似度只作筛查。',extra)
