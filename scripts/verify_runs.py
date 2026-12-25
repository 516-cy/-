
"""Offline chain-of-evidence audit including pixel/signal assets and original inputs.
Uses no model for inference. May also run against the packaged candidate-only distribution.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from functools import lru_cache
import sys,argparse,json,csv
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,RUNS,sha,read,lines,real_path,safe_child,dump,now,revision,write_csv
from src.evaluation.runner import run_path,registered,recompute,inputs
from src.evaluation.metrics import load_pixel,per_case
from src.inference import verify_model
from src.evaluation.report import KEYS,TITLES

def require(ok,context):
    if not ok:raise ValueError(context)

@lru_cache(maxsize=100000)
def original(path,size,mtime):
    return sha(path)

def check(path,digest):
    p=real_path(path)
    stat=p.stat()
    require(original(p,stat.st_size,stat.st_mtime_ns)==digest,'input hash '+path)

def verify_one(variant,scope,ds,key):
    start=now()
    root=run_path(key)
    m=read(root/'run.json')
    require(m['status']=='completed' and m['failed']==0 and not m['subset'],key+' incomplete')
    require((m.get('variant','baseline'),m['scope'],m['dataset_id'],m['run_id'])==(variant,scope,ds,key),key+' wrong identity')
    card=verify_model(ds,variant)
    require(read(root/'model.json')==card and card['files']==m['model_assets'] and
        card['model_version']==m['model_version'] and card['files']['infer.onnx']==m['model_hash'],key+' model')
    require(card['train_git']==m['model_train_git'] and m['training_dataset_version']==
        card.get('training_version',card['data_version']),key+' model source')
    require(recompute(key)['ok'],key+' metrics')
    expected,version=inputs(ds,scope)
    source=lines(root/'inputs.jsonl')
    require(version==m['test_version'] and expected==source,key+' current cohort mismatch')
    index=read(root/'index.json')
    problems={r['case_id']:r for r in lines(root/'badcases.jsonl')}
    require(len(problems)==m['bad_count'] and len(index)==m['succeeded']==len(source),key+' sizes')
    require({p.stem for p in (root/'badcases').glob('*.json')}==set(problems),key+' missing single records')
    with (root/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        csv_rows=list(csv.DictReader(f))
    require(len(csv_rows)==len(index),key+' CSV row count')
    report=(root/'report.html').read_text(encoding='utf8')
    require(all(str(r) in report for r in [key,m['model_version'],m['prediction_hash'],m['input_hash']]),key+' exported report')
    for k in KEYS[ds]:
        if m['metrics'][k] is None:continue
        require(f"{m['metrics'][k]:.4f}" in report and TITLES[k] in report,key+' report value '+k)
    log=(root/'run.log').read_text(encoding='utf8').splitlines()
    require(key in log[0] and 'END status=completed' in log[-1],key+' run log')
    logged=[s.split('  OK ')[1].split()[0] for s in log if '  OK ' in s]
    require(logged==[r['case_id'] for r in source],key+' log indexing')
    counts=Counter()
    with (root/'predictions.jsonl').open('rb') as f:
        for c,t in zip(source,csv_rows):
            cid=c['case_id'];context=key+' '+cid
            i=index[cid]
            require(i['offset']==f.tell(),context+' offset')
            r=json.loads(f.readline())
            require(all(r[k]==v for k,v in c.items()) and r['model_version']==m['model_version'] and r['run_id']==key,context+' mapping')
            g=r['ground_truth'];p=r['prediction'];a=r['artifacts']
            require(t['case_id']==cid and t['ground_truth']==g['label'] and t['prediction']==p['label']
                and float(t['score'])==p['score'] and float(t['threshold'])==p['threshold'],context+' tabular values')
            for path,digest in [(c['input_path'],c['sha256']),(c.get('annotation_path'),c.get('annotation_sha256')),
                                (g.get('mask_path'),g.get('mask_sha256'))]:
                if path:check(path,digest)
            heat=mask=None
            if ds=='D02':
                heat,mask=load_pixel(root,r)
                require(float(heat.max())==p['score'] and int((heat>=p['pixel_threshold']).sum())==p['predicted_pixels'],context+' map score')
                counts['maps']+=1
            if ds in ('D04','D05'):
                file=safe_child(root,a['signal'])
                require(sha(file)==a['signal_sha256'],context+' audio digest')
                with np.load(file,allow_pickle=False) as raw:
                    mel,wave=raw['mel'],raw['waveform']
                    require(mel.shape==(64,497) and wave.shape==(800,2) and
                      np.isfinite(mel).all() and np.isfinite(wave).all(),context+' audio features')
                counts['audio']+=1
            assessment=per_case(ds,r,heat,mask,m['parameters'].get('localization_iou',.1))
            require(assessment==r['assessment'],context+' assessment')
            require(i['label']==g['label'] and i['score']==p['score'] and i['predicted']==p['label']
                and i['problems']==assessment['problems'],context+' case list')
            require(bool(assessment['problems'])==(cid in problems),context+' problem flag')
            if cid in problems:
                b=problems[cid]
                require(read(root/'badcases'/(cid+'.json'))==b,context+' badcase copy')
                require(b['input_sha256']==c['sha256'] and b['actual_output']==p and b['ground_truth']==g and
                   b['assessment']==assessment and b['parameters']==m['parameters'] and b['model_version']==m['model_version']
                   and b['run_id']==key and b['case_id']==cid,context+' badcase join')
                counts['problems']+=1
        require(not f.read(),key+' extra predictions')
    require(counts['problems']==len(problems),key+' problem tallies')
    return dict(dataset=ds,variant=variant,scope=scope,run=key,n=len(index),errors=len(problems),
        maps=counts['maps'],signals=counts['audio'],input_hash=m['input_hash'],prediction_hash=m['prediction_hash'],
        version=m['model_version'],start=start,end=now(),status='PASS')

def execute(out):
    out=Path(out)
    audit=dict(started=now(),git=revision(),portable=(HOME/'PORTABLE').is_file(),runs=[],ok=False)
    seen=set();cohorts={}
    for variant,scope,ds,key in registered():
        if key in seen:raise ValueError('experiment registered twice')
        seen.add(key)
        rec=verify_one(variant,scope,ds,key)
        require(cohorts.setdefault((scope,ds),rec['input_hash'])==rec['input_hash'],'unmatched comparisons')
        print(now(),key,variant,scope,rec['n'],'PASS',flush=True)
        audit['runs'].append(rec);dump(out/'audit.json',audit)
    require(seen and len(cohorts)>0,'no frozen experiments')
    audit.update(finished=now(),ok=True,tasks=len(seen),counts={k:sum(r[k] for r in audit['runs']) for k in ['n','errors','maps','signals']})
    dump(out/'audit.json',audit);write_csv(out/'audit.csv',audit['runs'])
    print('ALL VERIFIED',audit['tasks'],audit['counts'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HOME/'reports/generated/integrity')
    args=p.parse_args();execute(args.out)
