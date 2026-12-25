"""Verify complete official pump ZIPs and map every member, preserving the frozen v1 working set.
DUE train files and additional noise mixes are indexed separately. Existing WAVs must match byte for byte.
"""
from __future__ import annotations
import argparse,hashlib,re,sys,os,zipfile,concurrent.futures as cf,time,zlib
from collections import Counter
from pathlib import Path,PurePosixPath
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import DATA,ddir,safe_child,save_text,dump,read,lines,write_csv,write_lines,sha,hash_obj,now,revision
from scripts.fetch_audio import ARCHIVES
from src.data.pump import label_fields,inspect_wav
from src.data.audit import assert_disjoint

def describe(ds,rel,frozen):
    if ds=='D05' and '/train/' in rel:
        m=re.fullmatch(r'dev_data_pump/pump/train/(section_0[012])_(source|target)_train_normal_(\d+)(_.+)?\.wav',rel)
        if not m:raise ValueError('unexpected DUE training name '+rel)
        unit,condition,idx,_=m.groups()
        return dict(sample_id=f'D05_{unit}_{condition}_train_normal_{idx}',unit=unit,condition=condition,
              label='normal',published='train',split='reserve',group_id=unit,recording_key=rel,
              baseline_member=False,purpose='archive_only')
    desc=label_fields(ds,rel)
    if rel in frozen:
        if desc['sample_id']!=frozen[rel]['sample_id'] or desc['label']!=frozen[rel]['label']:
            raise ValueError('baseline/source mapping mismatch '+rel)
        return dict(**desc,baseline_member=True,purpose='v1_'+desc['split'])
    if ds!='D04':raise ValueError('unexpected extra labeled fraction')
    # No additional file from a development unit may enter the extension test.
    desc['split']='test' if desc['unit']=='id_06' else 'reserve'
    return dict(**desc,baseline_member=False,purpose='extension_test' if desc['unit']=='id_06' else 'archive_only')

def check_archive(name,folder,workers=3):
    if name not in ARCHIVES:raise ValueError('unknown archive')
    begin=now()
    source=folder/name;record,expected,published=ARCHIVES[name]
    if source.stat().st_size!=expected:raise ValueError('archive bytes differ')
    with source.open('rb') as stream:
        actual=hashlib.file_digest(stream,'md5').hexdigest()
    if published!=actual:raise ValueError('archive failed published MD5 '+name)
    ds='D05' if name=='dev_data_pump.zip' else 'D04'
    root=ddir(ds);raw=root/'raw'
    frozen={r['source_path']:r for r in lines(root/'splits/manifest.jsonl')}
    log=AuditLog(root/'inventory_full')
    report=log.directory/(name[:-4]+'.json')
    expected_n=4209 if ds=='D05' else 4205
    print(begin,name,'MD5 matches; decoding',expected_n,flush=True)
    def safe_path(z):
        k=z.filename
        if not k.startswith('pump/') or not k.endswith('.wav') or '\\' in k or '..' in PurePosixPath(k).parts or ':' in k:
            raise ValueError('invalid member name: '+k)
        return name[:-4]+'/'+k
    with zipfile.ZipFile(source) as archive:
        entries=sorted((i for i in archive.infolist() if not i.is_dir()),key=lambda i:i.filename)
        if len(entries)!=expected_n or len({e.filename for e in entries})!=expected_n:
            raise ValueError('duplicate filename or missing WAV file')
        # Validate the entire member list before writing. Create shared parent directories
        # once, so parallel workers never traverse a half-created directory on Windows.
        targets=[]
        for z in entries:
            rel=safe_path(z)
            dest=safe_child(raw,rel)
            meta=describe(ds,rel,frozen)
            if z.file_size>3000000:raise ValueError('unexpected audio size')
            targets.append((z,rel,dest,meta))
        if len({dest for _,_,dest,_ in targets})!=len(entries):
            raise ValueError('multiple members share a destination')
        for folderpath in sorted({dest.parent for _,_,dest,_ in targets}):
            folderpath.mkdir(parents=True,exist_ok=True)
        def decode(target):
            z,rel,dest,meta=target
            if safe_child(raw,rel)!=dest:raise ValueError('member location changed '+rel)
            data=archive.read(z)
            digest=hashlib.sha256(data).hexdigest()
            if dest.exists():
                if sha(dest)!=digest:raise ValueError('existing original differs '+rel)
            else:
                tmp=dest.with_suffix('.ingest.part')
                tmp.write_bytes(data);tmp.replace(dest)
            info=inspect_wav(dest,{'bytes':z.file_size,'crc32':f'{z.CRC:08x}'})
            if info['channels']!=(1 if ds=='D05' else 8) or info['sha256']!=digest:raise ValueError('PCM contract mismatch')
            if rel in frozen and digest!=frozen[rel]['sha256']:raise ValueError('published subset hash changed')
            return dict(dataset_id=ds,source_path=rel,archive=name,member=z.filename,bytes=z.file_size,**meta,**info)
        with cf.ThreadPoolExecutor(workers) as pool:
            rows=[]
            for k,r in enumerate(pool.map(decode,targets),1):
                rows.append(r)
                if k%500==0:print(now(),name,k,len(entries),flush=True)
    if not {r['source_path'] for r in rows if r['baseline_member']}=={s for s in frozen if s.startswith(name[:-4]+'/')}:
        raise ValueError('frozen subset not fully present')
    save=report.with_suffix('.jsonl')
    write_lines(save,rows)
    summary=dict(archive=name,record=record,bytes=expected,md5=published,md5_match=True,sha256=sha(source),
          begin=begin,end=now(),git=revision(),count=len(rows),decoded=len(rows),
          verified_crc32=len(rows),member_manifest_sha256=sha(save),baseline_member=sum(r['baseline_member'] for r in rows),
          by_purpose=dict(Counter(r['purpose'] for r in rows)))
    dump(report,summary)
    print(now(),'verified',summary,flush=True)
    return summary

class AuditLog:
    def __init__(self,p):
        self.directory=p
        self.directory.mkdir(parents=True,exist_ok=True)

def combine(ds):
    root=ddir(ds);out=root/'inventory_full'
    names=[k for k in ARCHIVES if (ds=='D05')==(k=='dev_data_pump.zip')]
    if any(not (out/(n[:-4]+'.json')).is_file() for n in names):return
    sources=[];rows=[]
    for n in names:
        p=out/(n[:-4]+'.json')
        meta=read(p);part=p.with_suffix('.jsonl')
        if not meta['md5_match'] or sha(part)!=meta['member_manifest_sha256']:raise ValueError('source record failed')
        sources.append(meta);rows.extend(lines(part))
    rows.sort(key=lambda r:r['sample_id'])
    assert_disjoint(rows)
    if len(rows)!=(12615 if ds=='D04' else 4209):raise ValueError('missing rows')
    if {r['source_path'] for r in rows}!={p.relative_to(root/'raw').as_posix() for p in (root/'raw').rglob('*.wav')}:
        raise ValueError('unexpected WAV outside official archive')
    if ds=='D04':
        clips=Counter(r['recording_key'] for r in rows)
        if set(clips.values())!={3}:raise ValueError('unpaired mixtures')
        for r in rows:
            if (r['split']=='test')!=(r['unit']=='id_06'):raise ValueError('invalid holdout')
    version='inventory-'+hash_obj(rows)[:12]
    write_lines(out/'manifest.jsonl',rows)
    write_csv(out/'inventory.csv',rows)
    checks=dict(version=version,dataset=ds,archives=sources,generated_at=now(),git=revision(),total=len(rows),
        distinct_sha256=len({r['sha256'] for r in rows}),working_set=sum(r['baseline_member'] for r in rows),
        formats=dict(Counter(f"{r['sample_rate']} Hz / {r['channels']} ch / {r['duration']} s" for r in rows)),
        grouped=dict(sorted(Counter(f"{r['unit']} / {r['condition']} / {r['label']}" for r in rows).items())),
        by_purpose=dict(Counter(r['purpose'] for r in rows)),by_label=dict(Counter(r['label'] for r in rows)),
        source_recordings=len({r['recording_key'] for r in rows}),manifest_sha256=sha(out/'manifest.jsonl'),
        baseline_manifest_sha256=sha(root/'splits/manifest.jsonl'),cross_split_exact=0,cross_split_groups=0)
    dump(out/'quality.json',checks)
    print(ds,version,checks['by_purpose'],flush=True)
    return checks

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archives',type=Path,default=DATA/'_archives')
    p.add_argument('--names',type=lambda s:s.split(','),default=list(ARCHIVES))
    p.add_argument('--workers',type=int,default=3)
    a=p.parse_args()
    if not 1<=a.workers<=8:raise ValueError('workers must be 1 to 8')
    for name in a.names:check_archive(name,a.archives,a.workers)
    for ds in ['D04','D05']:combine(ds)
if __name__=='__main__':main()
