
"""Bind recorded training inputs, registered evaluations and model assets to the Git checkout.

This checks the full delivery. scripts/verify_package.py checks the candidate-only ZIP.
Use --originals to rehash all source files and ZIPs. No inference or training occurs here.
"""
from __future__ import annotations
from functools import lru_cache
import argparse,sys,re,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import ROOT,HOME,DATA,GOLD,REGISTRY,sha,read,lines,hash_obj,ddir,now,revision,dump,safe_child
from src.inference import folder,base,verify_model
from src.evaluation.runner import registered,run_path

VARIANTS=('baseline','control','pilot')
LOCK=ROOT/'experiments/release.json'
SUMMARY=HOME/'reports/generated/integrity/provenance.json'

def insist(ok,context):
    if not ok:raise ValueError('provenance: '+context)

def train_source(ds,v):
    if v=='pilot':
        if ds in ('D02','D03'):return 'isolated'
        if ds=='D04':return 'inventory_full/development'
    return 'splits'

@lru_cache(maxsize=48)
def catalogue(ds,sub,split):
    rows=lines(ddir(ds)/sub/(split+'.jsonl'))
    lookup={r['sample_id']:r for r in rows}
    insist(len(lookup)==len(rows),ds+' repeated sample IDs')
    return lookup

def prove_train(ids,metadata,source,test,split):
    insist(len(ids)>0 and len(ids)==len(set(ids))==metadata[split+'_count'],'training count or duplicate')
    insist(hash_obj(ids)==metadata[split+'_signature'],'ordered sample IDs')
    insist(set(ids)<=source.keys(),split+' draws outside development manifest')
    chosen=[source[k] for k in ids]
    insist(all(r['split']==split and r['dataset_id']==metadata['dataset_id']
               and r['dataset_version']==metadata['dataset_version'] for r in chosen),'split or version differs')
    for field in ['sample_id','group_id','sha256']:
        insist(not {r[field] for r in chosen}&{r[field] for r in test},'held-out '+field+' in '+split)
    return hash_obj([(r['sample_id'],r['sha256'],r['group_id']) for r in chosen])

def training(ds,v):
    folder=base(ds,v)
    t=read(folder/'training.json');ids=read(folder/'training_inputs.json')
    insist(t['dataset_id']==ds and t.get('variant','baseline')==v,ds+' training configuration')
    source=train_source(ds,v)
    result={'training_sha256':sha(folder/'training.json'),'input_ids_sha256':sha(folder/'training_inputs.json'),
            'train_commit':t['git'],'version':t['dataset_version'],'split_root':source,'seed':t['seed']}
    test=[r for r in catalogue(ds,'inventory_full' if ds=='D04' else 'splits','manifest').values() if r['split']=='test']
    insist(bool(test),'missing test references')
    picked=[]
    for split in ('train','val'):
        src=catalogue(ds,source,split)
        sig=prove_train(ids[split],t,src,test,split)
        result[split]=dict(n=len(ids[split]),sample_sha256=t[split+'_signature'],id_input_group_sha256=sig)
        picked.append([src[k] for k in ids[split]])
    for field in ('sample_id','group_id','sha256'):
        left,right=({r[field] for r in items} for items in picked)
        insist(not left&right,'development overlap '+field)
    for f,h in t['artifacts'].items():
        insist(sha(safe_child(folder,f))==h,ds+' changed training asset '+f)
    result['trained_files']=t['artifacts']
    return result

def model_record(ds,v,training_data):
    card=verify_model(ds,v)
    source='D04' if ds=='D05' else ds
    trained=training_data[v+'/'+source]
    insist(card['train_git']==trained['train_commit'] and
           card.get('training_version',card['data_version'])==trained['version'],'model source '+v+'/'+ds)
    if ds=='D05':
        insist(card['files']==verify_model('D04',v)['files'],'unverified cross-domain weights')
    return dict(model_sha256=sha(folder(ds,v)/'model.json'),version=card['model_version'],source=source,
            assets=card['files'],train_commit=card['train_git'],export_commit=card['export_git'])

def evaluation(key,ds,scope,v,model):
    p=run_path(key)
    m=read(p/'run.json')
    tag=v+'/'+ds+'/'+scope
    insist((m['run_id'],m['dataset_id'],m.get('variant','baseline'),m['scope'])==(key,ds,v,scope),tag+' identity')
    insist(m['status']=='completed' and not m['failed'] and not m['subset'],tag+' incomplete')
    insist(m['model_version']==model['version'] and m['model_assets']==model['assets']
        and m['model_train_git']==model['train_commit'] and m['model_hash']==model['assets']['infer.onnx'],tag+' model')
    files={k:sha(p/k) for k in ['run.json','run.log','index.json','predictions.csv','report.html']}
    for name,attribute in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),
                ('metrics.json','metrics_hash'),('failures.jsonl','failure_hash'),('badcases.jsonl','badcase_hash')]:
        files[name]=sha(p/name)
        insist(files[name]==m[attribute],tag+' changed file '+name)
    return dict(id=key,commit=m['git'],model=m['model_version'],version=m['test_version'],n=m['succeeded'],sha256=files)

def original_files():
    seen={}
    for ds in REGISTRY:
        stream='inventory_full' if ds in ('D04','D05') else 'splits'
        members=catalogue(ds,stream,'manifest')
        for r in members.values():
            for name,field in [('source_path','sha256'),('annotation','annotation_sha256'),('mask','mask_sha256')]:
                if not r.get(name):continue
                path=safe_child(ddir(ds)/'raw',r[name])
                if path not in seen:seen[path]=sha(path)
                insist(seen[path]==r[field],'source checksum '+str(r[name]))
        print(now(),ds,len(members),'samples verified',flush=True)
    return len(seen)

def build(originals=False):
    insist(not (HOME/'PORTABLE').exists(),'use full delivery for this verification')
    data={};archives={};results={}
    for ds in REGISTRY:
        data[ds]={name:sha(ddir(ds)/'splits'/(name+'.jsonl')) for name in ('manifest','train','val','test')}
        if ds in ('D04','D05'):
            info=read(ddir(ds)/'inventory_full/quality.json')
            insist(info['manifest_sha256']==sha(ddir(ds)/'inventory_full/manifest.jsonl'),'inventory checksum '+ds)
            data[ds]['inventory_full']=info['manifest_sha256']
            for row in info['archives']:
                path=safe_child(DATA/'_archives',row['archive'])
                insist(row['md5_match'] and path.stat().st_size==row['bytes'] and row['decoded']==row['count'],'archive '+row['archive'])
                if originals:insist(sha(path)==row['sha256'],'changed archive '+row['archive'])
                archives[row['archive']]={k:row[k] for k in ('count','bytes','md5','sha256','record')}
    data['candidate']=sha(GOLD/'manifest.jsonl')
    fits={v+'/'+ds:training(ds,v) for v in VARIANTS for ds in REGISTRY if ds!='D05'}
    models={v+'/'+ds:model_record(ds,v,fits) for v in VARIANTS for ds in REGISTRY}
    for v,scope,ds,key in registered():
        name=v+'/'+ds+'/'+scope
        insist(name not in results,'repeated experiment '+name)
        results[name]=evaluation(key,ds,scope,v,models[v+'/'+ds])
    insist(len(results)==33 and len({r['id'] for r in results.values()})==33,'expected all frozen runs')
    return dict(schema=1,working_sets=data,audio_archives=archives,training=fits,models=models,experiments=results)

def commits(index):
    values={r['commit'] for r in index['experiments'].values()}
    for r in index['models'].values():values.update([r['train_commit'],r['export_commit']])
    for item in sorted(values):
        insist(re.fullmatch('[0-9a-f]{40}',item),'missing Git identity')
        ok=subprocess.run(['git','merge-base','--is-ancestor',item,'HEAD'],cwd=ROOT,stdout=subprocess.DEVNULL).returncode==0
        insist(ok,'commit outside history '+item)
    return sorted(values)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--freeze',action='store_true',help='Only for creation of an initial reproducibility manifest')
    p.add_argument('--originals',action='store_true')
    p.add_argument('--out',type=Path,default=SUMMARY)
    args=p.parse_args()
    start=now()
    index=build(args.originals)
    history=commits(index)
    count=original_files() if args.originals else None
    if args.freeze:
        insist(not LOCK.exists(),'existing manifest, refusing to replace')
        dump(LOCK,index)
    insist(read(LOCK)==index,'assets or registry differ from the Git version')
    report=dict(start=start,end=now(),git=revision(),passed=True,manifest_sha256=sha(LOCK),linked_commits=history,
             training=len(index['training']),models=len(index['models']),runs=len(index['experiments']),
             predictions=sum(r['n'] for r in index['experiments'].values()),rehash_archives=args.originals,
             rehashed_original_files=count)
    dump(args.out,report)
    print('PASS',report['manifest_sha256'],len(history),'commits',report['predictions'],'predictions',flush=True)

if __name__=='__main__':main()
