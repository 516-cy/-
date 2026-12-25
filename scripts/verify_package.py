
"""Verify original portable files and flag subsequent edits separately. Never changes the package."""
from pathlib import Path
import hashlib,sys,re,json
ROOT=Path(__file__).resolve().parents[1]

def verify(root=ROOT):
    root=Path(root).resolve()
    data=(root/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines()
    if not data:raise ValueError('empty release inventory')
    mutable=['golden_test_set/review/human_review.csv','golden_test_set/review/label_changes.csv','golden_test_set/versions/changelog.md']
    seen=set();changed=[];bad=[]
    for line in data:
        digest,rel=line.split('  ',1)
        if rel in seen or not re.fullmatch(r'[a-f0-9]{64}',digest):raise ValueError('invalid catalog')
        seen.add(rel)
        p=(root/rel).resolve()
        if not p.is_relative_to(root) or not p.is_file():bad.append(rel);continue
        with p.open('rb') as fp:
            if hashlib.file_digest(fp,'sha256').hexdigest()!=digest:
                (changed if rel in mutable else bad).append(rel)
    return dict(checked=len(data),ok=not bad,invalid_or_missing=bad,edited_review_files=changed)

if __name__=='__main__':
    result=verify()
    print(json.dumps(result,indent=2,ensure_ascii=False))
    if not result['ok']:raise SystemExit(1)
