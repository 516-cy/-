
"""Fetch the three public upstream training initializations. Never replace a local file."""
import hashlib,sys,urllib.request,shutil,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import MODELS,ROOT,read,sha
def fetch(name,url,digest,folder):
    dest=folder/name
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        req=urllib.request.Request(url,headers={'User-Agent':'QC-MVP/1.0 educational model download'})
        with urllib.request.urlopen(req,timeout=150) as response,tmp.open('wb') as out:
            shutil.copyfileobj(response,out)
        if sha(tmp)!=digest:raise ValueError('training initializer checksum mismatch '+name)
        if dest.exists():raise ValueError('file appeared during download')
        tmp.replace(dest)
    if sha(dest)!=digest:raise ValueError('existing initializer checksum mismatch '+name)
    print(name,'sha256',digest,flush=True)
if __name__=='__main__':
    folder=MODELS/'pretrained'
    folder.mkdir(parents=True,exist_ok=True)
    for w in read(ROOT/'configs/initializers.json'):
        fetch(w['file'],w['url'],w['sha256'],folder)
