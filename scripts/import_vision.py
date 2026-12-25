"""Import original unmodified image trees into the local, ignored data store."""
import argparse, shutil, sys, zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ddir, sha, dump, now, safe_child

HASHES = {'D01':'e2380725de34ad8e897a51d83a6ced863c95f1c0d2ed25ac9e810903840c9cd4',
          'D03':'a11236976a65d77edd41fa3f8a2803a583157bd7401efc5e7ef5532cf3a00437'}

def extract(ds, package):
    dest=ddir(ds)/'raw'
    digest=sha(package)
    if digest!=HASHES[ds]:
        raise ValueError(f'{ds} source checksum mismatch: {digest}')
    count=0
    with zipfile.ZipFile(package) as z:
        for x in z.infolist():
            if x.is_dir(): continue
            rel=PurePosixPath(x.filename)
            if ds=='D01':
                if rel.parts[1] not in ('PCBData','LICENSE','README.md'): continue
                rel=PurePosixPath(*rel.parts[1:])
            target=safe_child(dest,rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read(x))
            count+=1
    dump(ddir(ds)/'import.json',dict(sha256=digest,original=package.name,files=count,imported_at=now()))
    print(ds,count,digest,flush=True)

def directory(path):
    dest=ddir('D02')/'raw'
    if not (path/'screw'/'train'/'good').is_dir(): raise FileNotFoundError('MVTec AD root missing')
    for p in path.iterdir():
        if p.is_dir() and (p/'test').is_dir():
            shutil.copytree(p,dest/p.name,dirs_exist_ok=True)
            print('D02',p.name,flush=True)
        elif p.name in ('readme.txt','license.txt'):
            dest.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest/p.name)
    dump(ddir('D02')/'import.json',dict(original='mvtec_anomaly_detection',files=len(list(dest.rglob('*.png'))),
                                        imported_at=now()))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for arg in ['pcb','casting','mvtec']: ap.add_argument('--'+arg,type=Path)
    a=ap.parse_args()
    if a.pcb: extract('D01',a.pcb)
    if a.casting: extract('D03',a.casting)
    if a.mvtec: directory(a.mvtec)
