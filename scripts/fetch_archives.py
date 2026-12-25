
"""Download and verify all four original Zenodo Pump ZIPs, with resumable byte ranges.

The default fetch_audio.py mode can instead transfer only the first-round subset.
For existing complete ZIP files, this command does not contact Zenodo.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import argparse,sys,hashlib,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.fetch_audio import ARCHIVES,PartReader
from src.common import DATA,HOME,now,sha

def transfer(name,folder,cache,workers=3,chunk=32*1024**2):
    record,size,digest=ARCHIVES[name]
    target=folder/name
    folder.mkdir(exist_ok=True,parents=True)
    if target.exists():
        with target.open('rb') as f:match=hashlib.file_digest(f,'md5').hexdigest()==digest
        if not match or target.stat().st_size!=size:raise ValueError('local file differs, refusing to overwrite '+name)
    else:
        # Fill reusable blocks before assembling a new file.
        reader=PartReader(name,cache)
        jobs=[(a,min(a+chunk,size)) for a in range(0,size,chunk)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(reader.transfer,*j) for j in jobs]
            for i,task in enumerate(as_completed(futures),1):
                task.result()
                if i%5==0 or i==len(jobs):print(now(),name,i,len(jobs),flush=True)
        work=target.with_suffix('.assembling')
        h=hashlib.md5()
        with work.open('wb') as out:
            for start,end in jobs:
                block=reader.transfer(start,end)
                with block.open('rb') as part:
                    while raw:=part.read(1024**2):out.write(raw);h.update(raw)
        if h.hexdigest()!=digest or work.stat().st_size!=size:raise ValueError('integrity failure '+name)
        work.replace(target)
    print('verified',record,name,size,digest,sha(target),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,default=DATA/'_archives')
    p.add_argument('--cache',type=Path,default=HOME/'cache/audio')
    p.add_argument('--workers',type=int,default=3,choices=range(1,7))
    p.add_argument('--names',type=lambda value:value.split(','),default=list(ARCHIVES))
    a=p.parse_args()
    if not set(a.names)<=set(ARCHIVES):raise ValueError('unknown source name')
    for file in a.names:transfer(file,a.archives,a.cache,a.workers)

if __name__=='__main__':main()
