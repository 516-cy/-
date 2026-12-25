from collections import Counter,defaultdict
from pathlib import Path
from src.common import REGISTRY,ddir, sha
from src.data.audit import inspect_image, issue, finish

CLASSES=REGISTRY['D01']['labels']
def read_boxes(path,w,h):
    found=[]
    for lineno,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        x,y,x2,y2,label=map(int,line.split())
        if label not in range(1,7) or not (0<=x<x2<=w and 0<=y<y2<=h):
            raise ValueError(f'invalid class or bbox at line {lineno}')
        box={'class':CLASSES[label-1],'bbox':[x,y,x2,y2]}
        if box in found: raise ValueError(f'duplicate box at line {lineno}')
        found.append(box)
    if not found: raise ValueError('empty annotation for tested image')
    return found

def prepare():
    root=ddir('D01')/'raw'
    base=root/'PCBData'
    rows,issues=[],[]
    groups=defaultdict(set)
    files=[]
    for pub in ['trainval','test']:
        for l in (base/(pub+'.txt')).read_text(encoding='utf-8-sig').splitlines():
            if not l.strip():continue
            entry,anno=l.split()
            group=entry.split('/')[0]
            groups[group].add(pub)
            files.append((pub,group,base/entry,base/anno))
    used=set()
    counts=Counter()
    box_splits=defaultdict(Counter)
    for pub,g,src,anno in files:
        if g=='group77000' and pub=='trainval': split='val'
        elif pub=='trainval': split='train'
        elif groups[g]=={'test'}: split='test'
        else: split='reserve'
        tested=src.with_name(src.stem+'_test.jpg')
        temp=src.with_name(src.stem+'_temp.jpg')
        used.update([tested,temp,anno])
        try:
            if not anno.is_file():
                issue(issues,root,anno,'missing label for '+tested.name)
                continue
            if anno.stem!=src.stem: raise ValueError('label stem mismatch')
            info=inspect_image(tested)
            tinfo=inspect_image(temp)
            if (info['width'],info['height'])!=(tinfo['width'],tinfo['height']):
                raise ValueError('misaligned template dimensions')
            boxes=read_boxes(anno,info['width'],info['height'])
            for box in boxes:
                counts[box['class']]+=1
                box_splits[split][box['class']]+=1
            for kind,img,meta in [('test',tested,info),('temp',temp,tinfo)]:
                is_test=kind=='test'
                rows.append(dict(sample_id=f'D01_{src.stem}_{kind}',source_path=img.relative_to(root).as_posix(),
                    label='defect' if is_test else 'normal',published=pub,group_id=g,pair_id=src.stem,split=split,
                    reason='published test overlaps development board' if split=='reserve' else '',
                    annotation=anno.relative_to(root).as_posix() if is_test else '',
                    annotation_sha256=sha(anno) if is_test else '',
                    label_source='DeepPCB bbox' if is_test else 'DeepPCB defect-free reference template',
                    boxes=boxes if is_test else [],**meta))
        except (OSError,ValueError) as ex:
            issue(issues,root,tested,ex)
    for p in sorted(base.glob('group*/**/*')):
        if p.is_file() and p.suffix.lower() in {'.jpg','.txt'} and p not in used:
            issue(issues,root,p,'outside official lists','excluded')
    details=dict(pairs=len(rows)//2,box_counts=dict(counts),boxes=sum(counts.values()),
        split_boxes=dict(box_splits),shared_official_groups=sorted(k for k,v in groups.items() if len(v)>1),
        strict_test_groups=sorted(k for k,v in groups.items() if v=={'test'}),val_group='group77000',
        gt_policy='原始标注 1–6 依次对应 open, short, mousebite, spur, copper, pin-hole。模板只承担无缺陷对照。')
    return finish('D01',rows,issues,
        '只使用官方 trainval 开发，group77000 整板留作验证。测试仅取官方 test 独占板组。模板与原图同组，重叠组的官方测试裁片保留但不参训。',details)
