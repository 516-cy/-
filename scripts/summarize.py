
"""Generate directly inspectable, auditable tables without a database or model invocation."""
from __future__ import annotations
from pathlib import Path
from collections import Counter,defaultdict
import argparse,sys,csv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import REGISTRY,HOME,ROOT,MODELS,GOLD,read,lines,ddir,dump,sha,write_csv,save_text,now,revision
from src.evaluation.runner import registered,run_path,read_record
from src.evaluation.report import KEYS,TITLES
from src.evaluation.compare import compare
from src.evaluation.review import candidates,summary
from src.inference import verify_model,folder

def groups(truth,score):
    buckets=[]
    for name in sorted(set(truth)):
        subset=np.array([x for t,x in zip(truth,score) if t==name])
        a,b,c=np.quantile(subset,[.1,.5,.9])
        buckets.append(dict(group=name,n=len(subset),p10=float(a),median=float(b),p90=float(c)))
    return buckets

def generate(out):
    out=Path(out)
    tables=defaultdict(list);runs={};index={}
    allkeys=list(dict.fromkeys(sum(KEYS.values(),[]) + ['tp','fp','fn','tn','normal_images','normal_with_fp']))
    for v,scope,ds,key in registered():
        root=run_path(key)
        meta=read(root/'run.json');r=read(root/'metrics.json')
        if r!=meta['metrics'] or meta['status']!='completed':raise ValueError('metric mismatch')
        for filename,digest in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),('metrics.json','metrics_hash')]:
            if sha(root/filename)!=meta[digest]:raise ValueError('unverified run '+key)
        if meta['model_assets']!=verify_model(ds,v)['files']:raise ValueError('model not reproducible')
        index[(v,scope,ds)]=key
        runs[key]=dict(variant=v,scope=scope,dataset=ds,n=r['n'],model=meta['model_name'],version=meta['model_version'],
              data=meta['dataset_version'],cohort=meta['test_version'],metrics=r,bad=meta['bad_count'],
              problems=meta['problem_counts'],params=meta['parameters'],git=meta['git'],start=meta['started_at'],end=meta['ended_at'])
        prefix=dict(dataset=ds,scope=scope,variant=v,run_id=key)
        tables['runs'].append(dict(**prefix,model=meta['model_name'],version=meta['model_version'],data=meta['dataset_version'],
             test_version=meta['test_version'],n=r['n'],bad=meta['bad_count'],**{k:r.get(k) for k in allkeys},
             model_sha256=meta['model_hash'],prediction_sha256=meta['prediction_hash'],metrics_sha256=meta['metrics_hash'],
             input_sha256=meta['input_hash'],git=meta['git'],started_at=meta['started_at'],ended_at=meta['ended_at']))
        data=lines(root/'predictions.jsonl')
        if len(data)!=r['n']:raise ValueError('wrong number of scored rows')
        timing=np.array([x['prediction']['elapsed_ms'] for x in data])
        tables['timing'].append(dict(**prefix,n=len(data),median_ms=float(np.median(timing)),
             p95_ms=float(np.quantile(timing,.95)),mean_ms=float(timing.mean()),max_ms=float(timing.max())))
        for field in ['per_class','by_size','by_category','by_condition','by_unit_condition']:
            for name,vals in r.get(field,{}).items():
                tables[field].append(dict(**prefix,group=name,**vals))
        if scope=='candidate':
            crows=defaultdict(list)
            for x in data:
                for tag in x['scenarios']:crows[tag].append(x)
            for tag,rows in sorted(crows.items()):
                bad=sum(bool(x['assessment']['problems']) for x in rows)
                tables['scenarios'].append(dict(**prefix,scenario=tag,n=len(rows),flagged=bad,
                    not_flagged=len(rows)-bad,fraction_flagged=bad/len(rows)))
        if ds=='D01':
            events=Counter()
            for x in data:
                gt=x['ground_truth']['boxes']
                for event in x['assessment']['matches']:
                    if event['status']=='confusion':
                        events[(gt[event['nearest_gt']]['class'],event['class'])]+=1
            for (expected,result),total in events.most_common():
                tables['class_confusion'].append(dict(**prefix,true_class=expected,proposed_class=result,n=total))
        if ds=='D02':
            for name,rows in [
              ('<0.5%',[x for x in data if x['ground_truth']['label']=='anomaly' and x['ground_truth']['area_fraction']<.005]),
              ('>=0.5%',[x for x in data if x['ground_truth']['label']=='anomaly' and x['ground_truth']['area_fraction']>=.005])]:
                if not rows:continue
                miss=sum(x['prediction']['label']=='normal' for x in rows)
                loc=sum('定位不准' in x['assessment']['problems'] for x in rows)
                areas=np.array([x['assessment']['mask_iou'] or 0 for x in rows])
                tables['mask_size'].append(dict(**prefix,area=name,n=len(rows),missed=miss,detected=len(rows)-miss,
                        low_iou_given_detected=loc,median_iou_all_anomalies=float(np.median(areas))))
        if ds in ('D04','D05'):
            truth=[' / '.join(x['ground_truth'][k] for k in ('unit','condition','label')) for x in data]
            scores=[x['prediction']['score'] for x in data]
            for row in groups(truth,scores):tables['audio_scores'].append(dict(**prefix,**row))
        if scope=='test' and ds in ('D01','D04'):
            for label,tc in ([('normal','TC09'),('defect','TC08')] if ds=='D01' else [('normal','TC14'),('abnormal','TC15')]):
                x=next(x for x in data if x['ground_truth']['label']==label and
                       (ds!='D04' or x['ground_truth']['condition']=='6 dB'))
                p=x['prediction'];d=x['assessment']
                tables['fixed_cases'].append(dict(**prefix,test_case=tc,case_id=x['case_id'],truth=label,decision=p['label'],
                      score=p['score'],threshold=p['threshold'],detections=p.get('detections'),tp=d.get('tp'),fp=d.get('fp'),
                      fn=d.get('fn'),class_agrees=p['label']==label,problems=' / '.join(d['problems'])))
    for (v,scope,ds),key in index.items():
        if v=='baseline':continue
        a=index[('baseline',scope,ds)]
        comp=compare(a,key)
        dump(out/'paired'/scope/(ds+'-'+v+'.json'),comp)
        tables['paired'].append(dict(dataset=ds,scope=scope,reference=a,versus=key,variant=v,n=comp['n'],
             **comp['counts'],bad_reference=comp['first']['bad_count'],bad_other=comp['second']['bad_count']))
    meta=read(GOLD/'versions/v1.0-rc1.json')
    items=candidates()
    specification=read(ROOT/'configs/scenarios.json')
    for ds in REGISTRY:
        cases=[v for v in items if v['dataset_id']==ds]
        quality=read(ddir(ds)/'splits/quality.json')
        inv=ddir(ds)/'inventory_full/quality.json'
        info=read(inv) if inv.is_file() else None
        tables['coverage'].append(dict(dataset=ds,version=quality['version'],manifest=quality['manifest_sha256'],
             archive_files=info['total'] if info else quality['total'],working=quality['total'],
             **{p:quality['splits'].get(p,0) for p in ['train','val','test','reserve','aux']},
             candidate=len(cases),audit=sum(c['audit_sample'] for c in cases),
             grouped_train_test_overlap=quality['cross_split_groups'],byte_overlap=quality['cross_split_exact']))
        for v in ['baseline','control','pilot']:
            if (v,'test',ds) not in index:continue
            model=verify_model(ds,v)
            base=folder('D04' if ds=='D05' else ds,v);fit=read(base/'training.json')
            checks=model['parity']+model.get('verifier_parity',[])
            tables['models'].append(dict(dataset=ds,variant=v,name=model['model_name'],version=model['model_version'],
               trained_on='D04' if ds=='D05' else ds,train_n=fit['train_count'],val_n=fit['val_count'],
               train_commit=model['train_git'],export_commit=model['export_git'],train_dataset=fit['dataset_version'],
               n_parity=len(checks),all_pass=all(x['passed'] for x in checks),onnx_sha256=model['files']['infer.onnx'],
               train_ids_hash=fit['train_signature'],val_ids_hash=fit['val_signature']))
    for tag,entry in sorted(specification.items()):
        ds,name,criterion=entry
        tags=[c for c in items if tag in c['scenarios']]
        tables['scenario_coverage'].append(dict(id=tag,dataset=ds,name=name,tagged=len(tags),
              primary=sum(c['scenario']==tag for c in tags),audit_tagged=sum(c['audit_sample'] for c in tags),
              criterion=criterion))
    for name,rows in tables.items():write_csv(out/(name+'.csv'),rows)
    review=summary();review.pop('last')
    dump(out/'snapshot.json',dict(generated=now(),git=revision(),review=review,golden=meta,runs=runs,tables=tables))
    print('views',dict((name,len(r)) for name,r in tables.items()),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HOME/'reports/generated/tables')
    generate(p.parse_args().out)
