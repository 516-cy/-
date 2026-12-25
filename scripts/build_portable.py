
"""Package application source, offline Python, inference assets and frozen candidate experiments only.

The training corpus, uploads, local task history, signatures and comments are excluded.
The destination must be new. This script never removes an existing release or modifies a model.
"""
from __future__ import annotations
from pathlib import Path
import shutil,sys,subprocess,zipfile,json,hashlib,argparse,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ROOT,MODELS,GOLD,RUNTIME,REGISTRY,ddir,read,lines,sha,save_text,dump,write_csv,now,revision
from src.evaluation.review import candidates,check_integrity
from src.evaluation.runner import registered,run_path
from src.inference import verify_model,base,folder

def neutral_review(dest,items):
    # Deliberately omit local reviews and names in a redistributable copy.
    write_csv(dest/'golden_test_set/review/human_review.csv',
        [dict(case_id=c['case_id'],dataset_id=c['dataset_id'],scenario=c['scenario'],input_path=c['input_path'],
              source_label=c['ground_truth']['label'],audit_sample=int(c['audit_sample']),
              decision='',reviewer='',reviewed_at='',notes='') for c in sorted(items,key=lambda x:not x['audit_sample'])])
    write_csv(dest/'golden_test_set/review/label_changes.csv',[],['case_id','before','after','reviewer','reason','reviewed_at'])
    m=read(GOLD/'versions/v1.0-rc1.json')
    save_text(dest/'golden_test_set/versions/changelog.md',
        f"# 候选集变更\n\n{m['created']} · {m['version']} 初始候选快照，{m['total']} 项。"
        f"分层核验目标 {m['audit_target']} 项。便携副本未收录其他工作台的签名与核验事件。\n")

def copy(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if sha(src)!=sha(dest):raise ValueError('different files with the same target '+dest.name)
        return
    shutil.copyfile(src,dest)

def stage(dest):
    dest=Path(dest).resolve()
    if dest.exists():raise ValueError('choose an unused staging path')
    if dest.is_relative_to(HOME) or dest.is_relative_to(ROOT):raise ValueError('stage away from the active project')
    if not (HOME/'.runtime/python.exe').is_file():raise ValueError('Windows embedded Python missing')
    dest.mkdir(parents=True)
    commit=revision()
    if len(commit)!=40:raise ValueError('a Git checkout is required for release packaging')
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT).strip():
        raise ValueError('commit source changes before packaging')
    code=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').strip('\x00').split('\x00')
    for name in code:
        if name in ['.gitignore','.gitattributes','.dockerignore','Dockerfile','compose.yaml']:continue
        if name.startswith('experiments/') and not name.startswith('experiments/baseline_index/candidate/'):continue
        if name.endswith(('.pt','.pth','.onnx','.npz','.pem','.key','.env','.wav')):raise ValueError(name)
        copy(ROOT/name,dest/name)
    save_text(dest/'RELEASE',commit+'\n')
    save_text(dest/'PORTABLE','candidate-only\n')
    shutil.copytree(HOME/'.runtime',dest/'.runtime',ignore=shutil.ignore_patterns('__pycache__','*.pyc','*.pyo','bin'))
    for ds,record in REGISTRY.items():
        source=ddir(ds)
        target=dest/'datasets'/record['folder']
        shutil.copytree(source/'splits',target/'splits')
        if (source/'import.json').is_file():copy(source/'import.json',target/'import.json')
        full=source/'inventory_full'
        for name in ['quality.json','inventory.csv','manifest.jsonl']:
            if (full/name).is_file():copy(full/name,target/'inventory_full'/name)
    for name in ['manifest.jsonl','versions/v1.0-rc1.json']:
        copy(GOLD/name,dest/'golden_test_set'/name)
    rows=candidates()
    neutral_review(dest,rows)
    for c in rows:
        check_integrity(c)
        for rel in [c['input_path'],c.get('annotation_path'),c['ground_truth'].get('mask_path')]:
            if not rel:continue
            resolved=(HOME/rel).resolve()
            if not resolved.is_relative_to(GOLD) or resolved.is_symlink():raise ValueError('not an isolated test sample')
            copy(resolved,dest/rel)
    for name in ['controls','pilot']:
        src=HOME/('experiments/'+name+'.json')
        if src.is_file():dump(dest/'experiments'/src.name,{'candidate':read(src)['candidate']})
    models=[];runs=[]
    for v,scope,ds,key in registered(True):
        if scope!='candidate':raise ValueError('unexpected scope')
        card=verify_model(ds,v)
        meta=folder(ds,v)/'model.json'
        copy(meta,dest/meta.relative_to(HOME))
        assets=base(ds,v)
        for f in list(card['files'])+['training.json','training_inputs.json','epochs.csv','category_fit.csv','validation_curve.csv']:
            src=assets/f
            if src.exists():copy(src,dest/src.relative_to(HOME))
        models.append(dict(dataset=ds,variant=v,version=card['model_version']))
        root=run_path(key)
        m=read(root/'run.json')
        if not (m['scope']=='candidate' and not m['subset'] and m['status']=='completed' and m['model_assets']==card['files']
            and len(lines(root/'inputs.jsonl'))==sum(c['dataset_id']==ds for c in rows)):
            raise ValueError('unverified experiment '+key)
        for p in root.rglob('*'):
            if p.is_file() and (p.name in {'run.json','model.json','metrics.json','inputs.jsonl','index.json','predictions.jsonl',
                'predictions.csv','badcases.jsonl','report.html','run.log','failures.jsonl'} or
                (p.parent.name in ['maps','signals','badcases'] and p.suffix in ('.npz','.json'))):
                copy(p,dest/p.relative_to(HOME))
        runs.append(key)
    for foldername in ['runtime','badcases']:(dest/foldername).mkdir(exist_ok=True)
    save_text(dest/'启动工作台.cmd','@echo off\r\nsetlocal\r\ncd /d "%~dp0"\r\nset "QC_HOME=%CD%"\r\nset "QC_DATA=%CD%\\datasets"\r\ncall start.cmd %*\r\nendlocal\r\n')
    instructions=ROOT/'docs/portable.txt'
    if instructions.is_file():save_text(dest/'先读我.txt','\ufeff'+instructions.read_text(encoding='utf8'))
    dump(dest/'release.json',dict(created=now(),commit=commit,scope='candidate-only',cases=len(rows),configs=models,
        runs=runs,external_network_required=False,includes_reviews=False))
    paths=[p for p in sorted(dest.rglob('*')) if p.is_file()]
    for path in paths:
        if len(path.relative_to(dest).as_posix())>195:raise ValueError('unportable path '+str(path))
    save_text(dest/'SHA256SUMS.txt',''.join(f'{sha(p)}  {p.relative_to(dest).as_posix()}\n' for p in paths))
    print('Staged',len(paths),'files',len(runs),'runs',sum(p.stat().st_size for p in paths),'bytes',flush=True)
    return dest

def build_zip(dest,output):
    output=Path(output).resolve()
    if output.exists():raise ValueError('output already exists')
    if output.is_relative_to(dest):raise ValueError('place the package outside the staged copy')
    output.parent.mkdir(parents=True,exist_ok=True)
    partial=output.with_name(output.name+'.writing')
    with zipfile.ZipFile(partial,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for path in sorted(dest.rglob('*')):
            if path.is_file():
                name=path.relative_to(dest).as_posix()
                level=0 if path.suffix in ('.png','.jpg','.jpeg','.npz','.zip') else 3
                z.write(path,'QC/'+name,compress_type=zipfile.ZIP_DEFLATED if level else zipfile.ZIP_STORED,compresslevel=level)
    with zipfile.ZipFile(partial) as z:
        if z.testzip() is not None:raise ValueError('corrupt zip output')
    partial.replace(output)
    print('ZIP verified',output.name,sha(output),output.stat().st_size,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--zip',type=Path)
    a=p.parse_args()
    stage_root=stage(a.stage)
    if a.zip:build_zip(stage_root,a.zip)
