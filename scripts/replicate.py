
"""Build a clean experimental workspace under a fresh directory. Never mutates supplied assets.

Run from the source checkout with its training Python. The source folder and dataset pack
can be separate (QC_HOME). The new pack has its own models, frozen runs and trial identifiers.
"""
from __future__ import annotations
import argparse,os,sys,shutil,subprocess,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,HOME,DATA,MODELS,GOLD,REGISTRY,sha,read,lines,dump,save_text,ddir,now,revision

def call(dest,*args):
    env=os.environ.copy()
    env.update(QC_HOME=str(dest),QC_DATA=str(dest/'datasets'),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
               PYTHONIOENCODING='utf-8',YOLO_CONFIG_DIR=str(dest/'cache/ultralytics'),
               MPLCONFIGDIR=str(dest/'cache/matplotlib'),YOLO_OFFLINE='true',YOLO_AUTOINSTALL='false')
    cmd=[sys.executable,'-B','-u',*args]
    name='-'.join(x for x in args if not x.startswith('-') and '/' not in x and not Path(x).is_absolute())[:60] or Path(args[0]).stem
    out=dest/'reports/generated/rebuild'
    out.mkdir(parents=True,exist_ok=True)
    with (out/(name+'.log')).open('a',encoding='utf8') as f:
        print(now(),args,flush=True)
        print(now(),args,file=f,flush=True)
        p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
    if p.returncode:raise RuntimeError('step failed, see '+str(out/(name+'.log')))

def create(dest,include_archives=False,read_archives=False):
    dest=Path(dest).resolve()
    if dest.exists() or dest.is_relative_to(HOME) or dest.is_relative_to(ROOT):
        raise ValueError('a new directory outside the asset pack and checkout is required')
    if (HOME/'PORTABLE').exists():raise ValueError('requires full data')
    dest.mkdir(parents=True)
    assets=read(ROOT/'configs/initializers.json')
    for ds in REGISTRY:
        source=ddir(ds)
        target=dest/'datasets'/source.name
        print(now(),ds,'copying original files',flush=True)
        if ds in ('D04','D05'):
            # selection.json plus only its members are enough for v1 training and evaluation
            for manifest in sorted((source/'raw').glob('*/selection.json')):
                folder=target/'raw'/manifest.parent.name
                folder.mkdir(parents=True)
                shutil.copyfile(manifest,folder/'selection.json')
                for item in read(manifest)['selected']:
                    src=(manifest.parent/item['member']).resolve()
                    if not src.is_relative_to(manifest.parent.resolve()):raise ValueError('invalid audio member')
                    path=folder/item['member']
                    path.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(src,path)
        else:shutil.copytree(source/'raw',target/'raw')
        if (source/'import.json').exists():shutil.copyfile(source/'import.json',target/'import.json')
    if include_archives and not read_archives:
        shutil.copytree(DATA/'_archives',dest/'datasets/_archives')
    weights=dest/'models/pretrained';weights.mkdir(parents=True)
    for item in assets:
        name=item['file']
        shutil.copyfile(MODELS/'pretrained'/name,weights/name)
        if sha(weights/name)!=item['sha256']:raise ValueError('initializer differs '+name)
    call(dest,'-m','src.data.prepare',*REGISTRY)
    for ds in REGISTRY:
        for file in ['manifest.jsonl','train.jsonl','val.jsonl','test.jsonl']:
            expected=sha(ddir(ds)/'splits'/file)
            if sha(dest/'datasets'/ddir(ds).name/'splits'/file)!=expected:raise ValueError('split mismatch '+ds+' '+file)
    call(dest,'-m','src.evaluation.golden')
    if sha(dest/'golden_test_set/manifest.jsonl')!=sha(GOLD/'manifest.jsonl'):
        raise ValueError('candidate cohort changed')
    if include_archives:
        # The archive reader never writes into its input directory. Each target WAV
        # and inventory is independently generated under the new data root.
        archive_args=('--archives',str(DATA/'_archives')) if read_archives else ()
        call(dest,'scripts/audit_archives.py',*archive_args)
        for ds in ('D04','D05'):
            ref=ddir(ds)/'inventory_full/manifest.jsonl'
            rebuilt=dest/'datasets'/ddir(ds).name/'inventory_full/manifest.jsonl'
            if ref.is_file() and sha(ref)!=sha(rebuilt):raise ValueError('reconstructed inventory differs '+ds)
        call(dest,'scripts/prepare_mixtures.py')
    dump(dest/'reproduction.json',dict(created_at=now(),git=revision(),full_archives=include_archives,
         all_splits_match=True,candidate_sha256=sha(GOLD/'manifest.jsonl'),origin='independent copy',archive_input='shared read-only ZIP' if read_archives else 'local copy' if include_archives else 'subset'))
    print('new data pack verified',flush=True)
    return dest

def rebuild(dest,controls=False,pilot=False):
    dest=Path(dest).resolve()
    if dest==HOME or dest==ROOT or not (dest/'reproduction.json').is_file():raise ValueError('use an isolated replica')
    if any((dest/'models'/ds).exists() for ds in REGISTRY):raise ValueError('destination already contains a fit')
    if pilot and not read(dest/'reproduction.json')['full_archives']:raise ValueError('pilot requires --full-archives')
    for name in ['vision.train_pcb','vision.train_patch','vision.train_cast','audio.train']:
        call(dest,'-m','src.'+name)
    call(dest,'-m','src.export_models','D01','D02','D03','D04')
    for scope in ['test','candidate']:
        call(dest,'-m','src.evaluation.runner','run',*REGISTRY,'--scope',scope,'--freeze')
    if controls or pilot:
        call(dest,'-m','src.vision.train_pcb','--control')
        call(dest,'-m','src.vision.calibrate')
        call(dest,'-m','src.vision.train_cast','--frozen')
        call(dest,'-m','src.audio.control')
        call(dest,'-m','src.export_models','D01','D03','D04','--control')
        for scope in ['test','candidate']:
            call(dest,'-m','src.evaluation.runner','run',*REGISTRY,'--scope',scope,'--control')
        refs=[]
        for x in (dest/'experiments/runs').glob('*/run.json'):
            m=read(x)
            if m['kind']=='control':refs.append(m['run_id'])
        if len(refs)!=10:raise ValueError('missing control assessments')
        call(dest,'scripts/index_controls.py',*sorted(refs))
    if pilot:
        call(dest,'scripts/prepare_isolated.py','D03','D02')
        call(dest,'-m','src.vision.train_patch','--isolated')
        call(dest,'-m','src.vision.train_cast','--isolated')
        call(dest,'-m','src.export_models','D02','D03','--pilot')
        call(dest,'-m','src.vision.train_verifier')
        call(dest,'-m','src.audio.train_mixtures')
        call(dest,'-m','src.export_models','D04','--pilot')
        call(dest,'scripts/run_extended.py')
        call(dest,'scripts/run_pilot.py','D01','D02','D03','D04','D05','--extended')
    call(dest,'scripts/verify_runs.py')
    call(dest,'scripts/summarize.py')
    print('Replica complete. Source model parameters and experiment files were not changed.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--fit',action='store_true')
    p.add_argument('--controls',action='store_true')
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--full-archives',action='store_true')
    p.add_argument('--read-archives',action='store_true',
                   help='Read the original ZIP files in place and reconstruct every WAV in the new directory.')
    p.add_argument('--prepared',action='store_true',help='use previous clean --dest without fitting')
    a=p.parse_args()
    if not a.prepared:create(a.dest,a.full_archives or a.pilot or a.read_archives,a.read_archives)
    if a.fit or a.controls or a.pilot:rebuild(a.dest,a.controls,a.pilot)
