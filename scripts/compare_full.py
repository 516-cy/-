
"""Compare two complete fits, including controls, extensions and sensitive split checks.

The compact archive stores the replica's own scores and experiment metadata. Duplicate
NPZ files already present in the primary delivery are referenced by path and SHA-256.
Only identifiers, hashes and task outputs are exported. No reviewers or uploads are used.
"""
from __future__ import annotations
import argparse,sys,zipfile,hashlib,os,json,re
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,REGISTRY,ddir,hash_obj,sha,dump,read,lines,write_csv,write_lines,now,revision,safe_child
from src.evaluation.runner import registered
from scripts.compare_rebuild import record,deltas

def require(ok,msg):
    if not ok:raise ValueError(msg)

def audit_index(home):
    path=home/'reports/generated/integrity/audit.json'
    meta=read(path)
    require(meta['ok'] and meta['tasks']==33 and not meta['portable'],'expected complete independent audit')
    sources={(x['variant'],x['scope'],x['dataset']):x['run'] for x in meta['runs'] if x['status']=='PASS'}
    require(len(sources)==len(set(sources.values()))==33,'unexpected run set')
    return sources

def export_index(root,entry,key):
    version,scope,ds=entry
    run=safe_child(root/'experiments/runs',key)
    data=read(run/'run.json')
    require(data['status']=='completed' and not data['failed'] and not data['subset'],'incomplete '+key)
    require((data.get('variant','baseline'),data['scope'],data['dataset_id'],data['run_id'])==(*entry,key),'run identity')
    for rel,f in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),
                  ('metrics.json','metrics_hash'),('badcases.jsonl','badcase_hash'),('failures.jsonl','failure_hash')]:
        require(sha(run/rel)==data[f],'changed '+key+' '+rel)
    require(read(run/'metrics.json')==data['metrics'],'metrics differ '+key)
    return run,data

def signature(p):
    return hash_obj({k:{name:x for name,x in v.items() if name!='seconds'} for k,v in read(p).items()})

def model_check(original,copy,version,ds):
    sub={'baseline':'','control':'controls','pilot':'pilot'}[version]
    folders=[root/'models'/sub/ds for root in (original,copy)]
    a,b=(read(d/'model.json') for d in folders)
    for i,(folder,card) in enumerate(zip(folders,[a,b])):
        require(all(sha(safe_child(folder,f))==h for f,h in card['files'].items()),'changed asset '+str(folder))
    t,u=(read(d/'training.json') for d in folders)
    keys=['dataset_version','train_signature','val_signature','seed','params','train_count','val_count']
    different=[k for k in keys if t.get(k)!=u.get(k)]
    require(not different,'changed training protocol '+ds+' '+version+' '+str(different))
    require(read(folders[0]/'training_inputs.json')==read(folders[1]/'training_inputs.json'),'training membership changed '+ds)
    changes=sorted(k for k in a['files'].keys()|b['files'].keys() if a['files'].get(k)!=b['files'].get(k))
    time_only=bool(ds=='D02' and changes==['calibration.json'] and
                 signature(folders[0]/'calibration.json')==signature(folders[1]/'calibration.json'))
    result=dict(variant=version,dataset=ds,original=a['model_version'],replica=b['model_version'],
            same_ordered_inputs=True,protocol_equal=True,train_count=t['train_count'],val_count=t['val_count'],
            onnx_equal=a['files']['infer.onnx']==b['files']['infer.onnx'],changed_assets=', '.join(changes),
            only_calibration_runtime=time_only,changed_semantics=bool(changes) and not time_only,
            original_train_git=t['git'],rebuilt_train_git=u['git'],rebuilt_export_git=b['export_git'])
    return result,folders[1]

def scan_cases(lhs,rhs,a,b,entry,proofs,overlay):
    variant,scope,ds=entry
    left=lines(lhs/'predictions.jsonl');right=lines(rhs/'predictions.jsonl')
    require(len(left)==len(right)==a['succeeded']==b['succeeded'],'mismatched predictions')
    gaps=[];count=Counter()
    for x,y in zip(left,right):
        require((x['case_id'],x['sha256'],x['ground_truth'])==(y['case_id'],y['sha256'],y['ground_truth']),'case changed')
        u,v=record(x),record(y)
        delta=abs(u['score']-v['score']);gaps.append(delta)
        count['labels']+=int(u['label']!=v['label'])
        count['payloads']+=int(u!=v)
        count['details']+=int(x['assessment']!=y['assessment'])
        count['artifacts']+=int(x['artifacts']!=y['artifacts'])
        proofs.append(dict(variant=variant,scope=scope,dataset=ds,case_id=x['case_id'],source_sha256=x['sha256'],
                first=u['score'],replica=v['score'],change=delta,same_label=u['label']==v['label'],
                same_output=u==v,same_artifacts=x['artifacts']==y['artifacts'],
                same_assessment=x['assessment']==y['assessment'],first_output=hash_obj(u),rebuilt_output=hash_obj(v)))
        for key in ('maps','signal'):
            if key not in y['artifacts']:continue
            require(key in x['artifacts'],'original artifact missing')
            ref=safe_child(lhs,x['artifacts'][key])
            target=safe_child(rhs,y['artifacts'][key])
            ha=x['artifacts'][key+'_sha256'];hb=y['artifacts'][key+'_sha256']
            require(sha(ref)==ha and sha(target)==hb,'evidence changed after recording')
            overlay.append((target,hb,ref if ha==hb else None))
    return dict(rows=len(gaps),max_score_delta=max(gaps),decision_changes=count['labels'],
       output_changes=count['payloads'],artifact_changes=count['artifacts'],assessment_changes=count['details'])

def save_zip(root,out,files,overlay):
    # Do not duplicate data already verified to be present byte for byte in the main package.
    dest=out/'independent_results.zip'
    draft=dest.with_suffix('.zip.tmp')
    manifest=[]
    with zipfile.ZipFile(draft,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        for f in sorted(set(files)):
            rel=f.relative_to(root).as_posix()
            z.write(f,rel)
            manifest.append(sha(f)+'  '+rel+'\n')
        for f,h,origin in overlay:
            if origin is None:
                rel=f.relative_to(root).as_posix()
                z.write(f,rel,compress_type=zipfile.ZIP_STORED)
                manifest.append(h+'  '+rel+'\n')
        z.write(out/'artifacts.csv','artifacts.csv')
        manifest.append(sha(out/'artifacts.csv')+'  artifacts.csv\n')
        z.writestr('SHA256SUMS.txt',''.join(manifest))
    with zipfile.ZipFile(draft) as z:
        require(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'broken replica archive')
        for row in z.read('SHA256SUMS.txt').decode().splitlines():
            h,name=row.split('  ',1)
            require(hashlib.sha256(z.read(name)).hexdigest()==h,'archive validation '+name)
    draft.replace(dest)
    return sha(dest)

def compare(root,out,keep=False,primary=False):
    root=root.resolve();out=out.resolve()
    require(root!=HOME and (root/'reproduction.json').exists(),'separate replica required')
    require(not out.is_relative_to(root),'write evidence outside the rebuild')
    meta=read(root/'reproduction.json')
    require(meta['full_archives'] and meta['all_splits_match'],'complete fresh fit required')
    if primary:
        earlier={(v,scope,ds):key for v,scope,ds,key in registered() if v=='baseline' and scope!='extended'}
        later={(v,scope,ds):read(root/f'experiments/baseline_index/{scope}/{ds}.json')['run_id'] for v,scope,ds in earlier}
        require(len(earlier)==10,'primary set incomplete')
    else:
        earlier=audit_index(HOME);later=audit_index(root)
        require(earlier=={(v,s,d):k for v,s,d,k in registered()},'source audit does not match registry')
        require(earlier.keys()==later.keys(),'different scopes')
    require(set(earlier.values()).isdisjoint(later.values()),'expected independent experiment identifiers')
    out.mkdir(exist_ok=True,parents=True)
    files=[root/'reproduction.json']
    splits=[];fits=[];runs=[];metrics=[];cases=[];overlay=[]
    def validate(rel):
        ha=sha(HOME/rel);hb=sha(root/rel)
        splits.append(dict(file=rel,source=ha,replica=hb,equal=ha==hb))
        require(ha==hb,'data partition differs '+rel)
    validate('golden_test_set/manifest.jsonl')
    for ds in REGISTRY:
        name='datasets/'+ddir(ds).name+'/'
        for part in ('manifest','train','val','test'):validate(name+'splits/'+part+'.jsonl')
        if ds in ('D04','D05'):validate(name+'inventory_full/manifest.jsonl')
        if ds=='D04':
            for part in ('train','val'):validate(name+'inventory_full/development/'+part+'.jsonl')
        if not primary and ds in ('D02','D03'):
            for part in ('train','val'):validate(name+'isolated/'+part+'.jsonl')
    for variant in (('baseline',) if primary else ('baseline','control','pilot')):
        for ds in ('D01','D02','D03','D04'):
            item,folder=model_check(HOME,root,variant,ds)
            fits.append(item)
            files+=[p for p in folder.glob('*') if p.suffix in ('.json','.csv','.jsonl')]
            if ds=='D04':
                extra=folder.with_name('D05')/'model.json'
                require(read(extra)['files']==read(folder/'model.json')['files'],'D05 weights changed')
                files.append(extra)
    for entry,first in sorted(earlier.items()):
        variant,scope,ds=entry
        path,a=export_index(HOME,entry,first);rebuild,b=export_index(root,entry,later[entry])
        require(a['input_hash']==b['input_hash'],'input membership changed')
        checks=scan_cases(path,rebuild,a,b,entry,cases,overlay)
        scores=list(deltas(a['metrics'],b['metrics']))
        metrics.extend(dict(variant=variant,dataset=ds,scope=scope,field=k,first=x,replica=y,delta=gap) for k,x,y,gap in scores)
        runs.append(dict(variant=variant,scope=scope,dataset=ds,first=first,replica=later[entry],
              same_parameters=a['parameters']==b['parameters'],input_sha256=a['input_hash'],**checks,
              same_file=a['metrics_hash']==b['metrics_hash'],scalars=len(scores),
              max_metric_delta=max(t[3] for t in scores),replica_git=b['git']))
        files.extend(p for p in rebuild.iterdir() if p.is_file())
        print(now(),entry,checks['rows'],checks['output_changes'],flush=True)
    for key,rows in [('splits',splits),('models',fits),('runs',runs),('metrics',metrics),('by_sample',cases)]:
        write_csv(out/(key+'.csv'),rows)
    mapping=[dict(rebuilt=x.relative_to(root).as_posix(),sha256=digest,
                same_as=ref.relative_to(HOME).as_posix() if ref else '',stored_in_zip=ref is None and keep)
                for x,digest,ref in overlay]
    write_csv(out/'artifacts.csv',mapping)
    result=dict(generated=now(),git=revision(),initial_git=meta['git'],replica_data_verified=meta['created_at'],primary=primary,
          data_manifests=len(splits),models=len(fits),training_protocols_equal=True,
          onnx_equal=sum(row['onnx_equal'] for row in fits),
          only_calibration_runtime=sum(row['only_calibration_runtime'] for row in fits),
          asset_changes=sum(row['changed_semantics'] for row in fits),
          runs=len(runs),unchanged_parameters=sum(x['same_parameters'] for x in runs),artifacts=len(overlay),
          samples=len(cases),metrics=len(metrics),same_metric_files=sum(x['same_file'] for x in runs),
          max_score_delta=max(x['max_score_delta'] for x in runs),max_metric_delta=max(x['max_metric_delta'] for x in runs),
          **{k:sum(r[k] for r in runs) for k in ['decision_changes','output_changes','artifact_changes','assessment_changes']})
    result['identical_outputs']=all(not result[k] for k in ('decision_changes','output_changes','artifact_changes','assessment_changes','max_score_delta','max_metric_delta')) and result['unchanged_parameters']==len(runs)
    result['scope']='Same workstation, independent training. Excludes elapsed_ms, provenance, wall-clock metadata and run identifiers from prediction comparison.'
    if keep:
        files.extend((root/'experiments/baseline_index').glob('*/*.json'))
        if not primary:
            files.extend((root/'experiments').glob('*.json'))
            files.extend((root/'reports/generated/integrity').glob('audit.*'))
            files.extend((root/'reports/generated/extended').glob('*.*'))
        result['archive_sha256']=save_zip(root,out,files,overlay)
    dump(out/'comparison.json',result)
    print(result,flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('replica',type=Path)
    ap.add_argument('--out',type=Path,default=HOME/'reports/generated/replication_full')
    ap.add_argument('--archive',action='store_true')
    ap.add_argument('--primary-only',action='store_true')
    a=ap.parse_args()
    if a.primary_only and a.out==HOME/'reports/generated/replication_full':ap.error('use a different --out for a partial comparison')
    res=compare(a.replica,a.out,a.archive,a.primary_only)
    if not res['identical_outputs']:raise SystemExit(1)
