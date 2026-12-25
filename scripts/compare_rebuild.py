"""Compare independent fits in two asset roots. Never rewrites a source run or training output."""
from pathlib import Path
import argparse,sys,zipfile,shutil,os
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,REGISTRY,read,lines,sha,ddir,hash_obj,now,revision,dump,write_csv,save_text


def snapshot(root,ds,scope):
    key=read(root/f'experiments/baseline_index/{scope}/{ds}.json')['run_id']
    directory=root/'experiments/runs'/key
    meta=read(directory/'run.json')
    if meta['status']!='completed' or meta['failed'] or meta['subset'] or meta['scope']!=scope:
        raise ValueError('unexpected run '+key)
    for name,field in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),('metrics.json','metrics_hash')]:
        if sha(directory/name)!=meta[field]:
            raise ValueError('experiment hash mismatch '+key)
    return meta,directory


def record(r):
    return {k:v for k,v in r['prediction'].items() if k!='elapsed_ms'}


def deltas(a,b,prefix=''):
    if isinstance(a,dict):
        if set(a)!=set(b):raise ValueError('inconsistent metric keys')
        for name in a:
            yield from deltas(a[name],b[name],prefix+'/'+name)
    elif isinstance(a,(int,float)):
        yield prefix,a,b,abs(a-b)
    elif a!=b:
        raise ValueError('metric annotation or definition changed '+prefix)


def compare(replica,out,keep=False):
    replica=replica.resolve()
    if replica==HOME or not (replica/'reproduction.json').is_file():raise ValueError('replica must be independent')
    out.mkdir(exist_ok=True,parents=True)
    info=read(replica/'reproduction.json')
    candidate=sha(HOME/'golden_test_set/manifest.jsonl')
    if candidate!=sha(replica/'golden_test_set/manifest.jsonl'):raise ValueError('candidate differs')
    checks=[];cards=[];pairs=[];metrics=[];identities=[];files=[]
    for ds in REGISTRY:
        for name in ['manifest','train','val','test']:
            base=ddir(ds)/'splits'/(name+'.jsonl')
            other=replica/'datasets'/ddir(ds).name/'splits'/base.name
            a=sha(base);b=sha(other)
            checks.append(dict(dataset=ds,file=base.name,first=a,replica=b,match=a==b))
            if a!=b:raise ValueError('split changed')
        one=HOME/'models'/ds
        two=replica/'models'/ds
        first=read(one/'model.json');second=read(two/'model.json')
        source='D04' if ds=='D05' else ds
        left=read(HOME/'models'/source/'training.json')
        right=read(replica/'models'/source/'training.json')
        files.extend(f for f in two.glob('*') if f.suffix in ['.json','.csv'])
        same_train=all(left[k]==right[k] for k in ['seed','params','train_signature','val_signature','dataset_version'])
        if not same_train:raise ValueError('replica used different model settings')
        changes=[k for k,v in first['files'].items() if v!=second['files'].get(k)]
        time_only=False
        if ds=='D02' and changes==['calibration.json']:
            def canonical(p):
                return {cat:{k:v for k,v in row.items() if k!='seconds'}
                    for cat,row in read(p/'calibration.json').items()}
            time_only=canonical(one)==canonical(two)
        cards.append(dict(dataset=ds,trained_on=source,first_version=first['model_version'],
                rebuilt_version=second['model_version'],training_inputs_parameters_match=same_train,
                first_train_git=left['git'],rebuilt_train_git=right['git'],
                graph_sha256=second['files']['infer.onnx'],graph_same=first['files']['infer.onnx']==second['files']['infer.onnx'],
                changed_assets=','.join(changes),only_seconds_in_calibration=time_only,substantive_change=bool(changes) and not time_only))
        for scope in ['test','candidate']:
            m,path=snapshot(HOME,ds,scope)
            r,dest=snapshot(replica,ds,scope)
            if m['input_hash']!=r['input_hash'] or m['parameters']!=r['parameters']:
                raise ValueError('cohorts or parameters differ')
            a=lines(path/'predictions.jsonl')
            b=lines(dest/'predictions.jsonl')
            if len(a)!=len(b) or len(a)!=m['succeeded']:raise ValueError('length mismatch')
            changed=score_changes=decision_changes=artifact_changes=0
            max_score_delta=0.
            for x,y in zip(a,b):
                if (x['case_id'],x['sha256'],x['ground_truth'])!=(y['case_id'],y['sha256'],y['ground_truth']):
                    raise ValueError('different case')
                op=record(x);re=record(y)
                score_delta=abs(float(op['score'])-float(re['score']))
                max_score_delta=max(score_delta,max_score_delta)
                score_changes+=int(score_delta>0)
                decision_changes+=int(op['label']!=re['label'])
                artifact_changes+=int(x['artifacts']!=y['artifacts'])
                changed+=int(op!=re)
                identities.append(dict(dataset=ds,scope=scope,case_id=x['case_id'],original_sha256=x['sha256'],
                    original_score=op['score'],rebuilt_score=re['score'],label_same=op['label']==re['label'],
                    first_prediction_sha256=hash_obj(op),rebuilt_prediction_sha256=hash_obj(re),
                    same_payload=bool(op==re),same_artifact_reference=x['artifacts']==y['artifacts']))
            measures=list(deltas(m['metrics'],r['metrics']))
            metrics.extend(dict(dataset=ds,scope=scope,key=k,original=v,rebuilt=u,absolute_error=d) for k,v,u,d in measures)
            pairs.append(dict(dataset=ds,scope=scope,n=len(a),original_run=m['run_id'],rebuilt_run=r['run_id'],
                input_sha256=m['input_hash'],label_changes=decision_changes,score_changes=score_changes,
                max_score_delta=max_score_delta,payload_changes=changed,artifact_changes=artifact_changes,
                numeric_metrics=len(measures),max_metric_delta=max(x[3] for x in measures),metric_file_match=m['metrics_hash']==r['metrics_hash']))
            files.extend(p for p in dest.rglob('*') if p.is_file() and p.parent.name!='badcases')
    for name,items in [('splits',checks),('cards',cards),('runs',pairs),('metrics',metrics),('by_sample',identities)]:
        write_csv(out/(name+'.csv'),items)
    report=dict(generated=now(),git=revision(),replica_started=info['created_at'],initial_git=info['git'],
       same_candidate_sha256=candidate,verified_splits=len(checks),same_graphs=sum(x['graph_same'] for x in cards[:4]),
       experiments=len(pairs),prediction_rows=len(identities),metrics_count=len(metrics),
       max_metric_delta=max(r['absolute_error'] for r in metrics),max_score_delta=max(r['max_score_delta'] for r in pairs),
       same_metrics_files=sum(r['metric_file_match'] for r in pairs),
       different_labels=sum(r['label_changes'] for r in pairs),changed_prediction_payloads=sum(r['payload_changes'] for r in pairs),
       changed_artifacts=sum(r['artifact_changes'] for r in pairs),
       ignored='Prediction timing is excluded. Run IDs, headers and provenance remain available in the original data.',
       validation=read(replica/'reports/generated/integrity/audit.json')['ok'])
    if keep:
        files+=[replica/'reproduction.json']
        files.extend(p for p in (replica/'experiments/baseline_index').rglob('*.json'))
        files.extend(p for p in (replica/'reports/generated/integrity').glob('*') if p.is_file())
        archive=out/'rebuilt_predictions.zip'
        tmp=out/'rebuilt_predictions.zip.tmp'
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
            for f in sorted(set(files)):
                z.write(f,f.relative_to(replica).as_posix(),compress_type=zipfile.ZIP_STORED if f.suffix=='.npz' else zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(tmp) as z:
            if z.testzip():raise ValueError('damaged backup')
        tmp.replace(archive)
        report['zip_sha256']=sha(archive)
    dump(out/'comparison.json',report)
    print(report,flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('replica',type=Path)
    p.add_argument('--out',type=Path,default=HOME/'reports/generated/reconstruction')
    p.add_argument('--archive',action='store_true')
    a=p.parse_args()
    compare(a.replica,a.out,a.archive)
