"""Checks shared by all four baseline tasks and the domain-shift extension."""
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image
from src.common import REGISTRY, SEED, ddir, dump, write_lines, write_csv, now, sha, hash_obj

def inspect_image(path):
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        im.load()
        if min(im.size)<1: raise ValueError('empty image')
        return {'width':im.width, 'height':im.height, 'mode':im.mode, 'sha256':sha(path)}

def issue(issues, root, path, reason, action='quarantine'):
    p=Path(path)
    issues.append(dict(source_path=p.relative_to(root).as_posix() if p.is_relative_to(root) else p.as_posix(),
                       reason=str(reason).replace(str(root),'<raw>'), action=action))

def assert_disjoint(rows):
    fields=['sha256','group_id']
    for field in fields:
        splits=defaultdict(set)
        for r in rows:
            if r['split'] in {'train','val','test'}:
                splits[r[field]].add(r['split'])
        overlap=[key for key,parts in splits.items() if len(parts)>1]
        if overlap: raise ValueError(f'Cross-split {field}: {overlap[:5]}')
    keys=[r['sample_id'] for r in rows]
    if len(set(keys))!=len(keys): raise ValueError('duplicate sample_id')

def finish(ds,rows,issues,policy,extra=None):
    if not rows: raise ValueError(f'{ds} has no readable samples')
    rows.sort(key=lambda r:r['sample_id'])
    by_sha=defaultdict(list)
    for r in rows: by_sha[r['sha256']].append(r)
    # Keep test membership in preference to training. Never count two exact copies.
    for group in by_sha.values():
        keep=None
        for r in sorted(group,key=lambda t:['test','val','train','reserve','aux'].index(t['split'])):
            if r['split'] in {'reserve','aux'}: continue
            if keep is None:
                keep=r
            else:
                r['split']='reserve'
                r['reason']='sha256 duplicate of '+keep['sample_id']
                issue(issues,ddir(ds)/'raw',r['source_path'],r['reason'],'reserve')
    assert_disjoint(rows)
    digest=hash_obj(rows)
    version=f"v1.0-{digest[:10]}"
    for r in rows:
        r.update(dataset_id=ds,dataset_version=version)
    dest=ddir(ds)/'splits'
    write_lines(dest/'manifest.jsonl',rows)
    for split in ['train','val','test','reserve','aux']:
        write_lines(dest/(split+'.jsonl'),[r for r in rows if r['split']==split])
    cols=['sample_id','dataset_id','dataset_version','source_path','sha256','label','group_id',
          'split','published','width','height','mode','sample_rate','channels','duration','unit','condition',
          'category','annotation','mask','reason']
    write_csv(dest/'inventory.csv',rows,cols)
    write_csv(dest/'issues.csv',issues,['source_path','reason','action'])
    distributions={}
    for split in sorted(set(r['split'] for r in rows)):
        distributions[split]=dict(Counter(r['label'] for r in rows if r['split']==split))
    quality=dict(dataset_id=ds,name=REGISTRY[ds]['name'],version=version,source=REGISTRY[ds]['source'],
                 generated_at=now(),seed=SEED,content_hash=digest,manifest_sha256=sha(dest/'manifest.jsonl'),
                 total=len(rows),valid_evaluation=sum(r['split']=='test' for r in rows),
                 splits=dict(Counter(r['split'] for r in rows)),labels=distributions,
                 unique_sha256=len(by_sha),duplicate_files=len(rows)-len(by_sha),
                 formats=dict(Counter(f"{r['width']}×{r['height']} {r['mode']}" if 'width' in r
                       else f"{r['sample_rate']} Hz / {r['channels']} ch / {r['duration']} s" for r in rows)),
                 split_policy=policy,cross_split_groups=0,cross_split_exact=0,
                 issues=dict(Counter(r['action'] for r in issues)),details=extra or {})
    dump(dest/'quality.json',quality)
    print(ds,version,quality['splits'],quality['issues'],flush=True)
    return quality
