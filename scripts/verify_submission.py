"""Read-only integrity check for the expanded 工单02 submission. Uses Python stdlib only."""
from __future__ import annotations
from pathlib import Path, PurePosixPath, PureWindowsPath
import argparse,hashlib,json,re,sys

def inventory(base):
    root=Path(base).resolve()
    manifest=root/'SHA256SUMS.txt'
    def member(raw):
        windows=PureWindowsPath(raw)
        if (windows.anchor or '\\' in raw or ':' in raw or '..' in windows.parts
            or PurePosixPath(raw).as_posix()!=raw or raw in ('.','SHA256SUMS.txt')):
            raise ValueError('清单含无效路径')
        target=(root/raw).resolve()
        if not target.is_relative_to(root) or target==root:raise ValueError('文件越界')
        return target
    if not manifest.is_file() or manifest.is_symlink():raise ValueError('请在完整解压后的工单02目录运行')
    seen=set()
    with manifest.open(encoding='utf-8-sig') as f:
        for line in f:
            digest,sep,rel=line.rstrip('\r\n').partition('  ')
            if not sep or not rel or rel.casefold() in seen or not re.fullmatch('[a-f0-9]{64}',digest):
                raise ValueError('清单格式错误或含重复项')
            seen.add(rel.casefold())
            yield rel,member(rel),digest
    if not seen:raise ValueError('未找到待校验记录')

def check(base,progress=None):
    entries=list(inventory(base));count=len(entries)
    missing=[];changed=[];inaccessible=[];total=0
    for i,(name,p,digest) in enumerate(entries,1):
        try:
            if not p.is_file():missing.append(name)
            else:
                with p.open('rb') as f:h=hashlib.file_digest(f,'sha256').hexdigest()
                if h!=digest:changed.append(name)
                total+=p.stat().st_size
        except OSError:inaccessible.append(name)
        if progress and (i==1 or i%500==0 or i==count):progress(i,count)
    return dict(files=count,bytes=total,missing=missing,changed=changed,inaccessible=inaccessible,
                ok=not (missing or changed or inaccessible))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--json',action='store_true')
    args=ap.parse_args()
    try:
        info=check(args.folder,None if args.json else lambda i,n:print(f'校验文件　{i:,} / {n:,}',flush=True))
    except (ValueError,OSError) as e:
        print(f'无法完成校验。{e}',file=sys.stderr)
        return 2
    if args.json:print(json.dumps(info,ensure_ascii=False,indent=2))
    elif info['ok']:print(f'校验通过。清单内 {info["files"]:,} 个文件均完整，合计 {info["bytes"]:,} 字节。')
    else:
        for key,title in [('missing','缺失'),('changed','内容已变更'),('inaccessible','无法读取')]:
            if info[key]:
                print(title,len(info[key]),'项')
                for name in info[key][:12]:print('  '+name)
        print('签核、修改记录或正式发布后，相关文件可能正常变更。先备份本人工作记录，再与全新解压的副本比较。')
    if not args.json:print('仅核对出厂清单所列文件。另存的个人数据、后续新增记录与签核有效性不在校验范围。')
    return 0 if info['ok'] else 1

if __name__=='__main__':raise SystemExit(main())
