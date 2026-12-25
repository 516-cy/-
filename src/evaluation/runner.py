"""Every run has a unique directory, immutable input manifest, evidence files and event log."""
from __future__ import annotations
import os,time,json,uuid,re,traceback,platform,sys
from pathlib import Path
from datetime import datetime
from functools import lru_cache
from collections import Counter
import numpy as np
from src.common import (REGISTRY,HOME,ROOT,MODELS,RUNS,GOLD,ddir,sha,read,lines,dump,write_lines,
                         save_text,now,hash_obj,revision,real_path,safe_child)
from src.evaluation.golden import all_test,case_from_row,CANDIDATE_VERSION
from src.evaluation.review import candidates,check_integrity
from src.evaluation.metrics import evaluate,per_case
from src.evaluation.badcase import record
from src.evaluation.report import make_report
from src.inference import card,model,params,verify_model
from src.vision.features import read_mask

def rid(ds):
    return f"{ds}-{datetime.now():%y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"

def run_path(run_id):
    if not re.fullmatch(r'D0[1-5]-\d{6}-\d{6}-[a-f0-9]{6}',run_id):
        raise ValueError('实验编号格式错误')
    return safe_child(RUNS,run_id)

def inputs(ds,scope='candidate',case_ids=None,upload=None):
    if scope=='upload':
        if not upload or upload['dataset_id']!=ds:raise ValueError('上传样本缺失')
        return [upload],'upload'
    if scope=='test':
        if (HOME/'PORTABLE').exists():raise ValueError('便携版只包含独立候选测试集。请在完整工程运行全量测试。')
        items=[case_from_row(r) for r in all_test(ds)]
        version='test@'+read(ddir(ds)/'splits'/'quality.json')['version']
    elif scope=='extended':
        if (HOME/'PORTABLE').exists():raise ValueError('便携包不含扩展测试原件')
        from src.evaluation.extension import pump_extension
        items,version=pump_extension(ds)
    elif scope=='candidate':
        items=[c for c in candidates() if c['dataset_id']==ds]
        version=CANDIDATE_VERSION
    elif scope=='formal':
        meta=GOLD/'versions/v1.0.json'
        if not meta.is_file(): raise ValueError('人工核验未完成，正式黄金集尚未发布')
        path=GOLD/'versions/v1.0.jsonl'
        if sha(path)!=read(meta)['sha256']:raise ValueError('正式集校验不通过')
        items=[c for c in lines(path) if c['dataset_id']==ds]
        version='v1.0'
    else:raise ValueError('未知样本来源')
    if case_ids is not None:
        lookup={c['case_id']:c for c in items}
        if not case_ids or len(set(case_ids))!=len(case_ids) or not set(case_ids)<=lookup.keys():
            raise ValueError('样本不在所选测试集或编号重复')
        items=[lookup[k] for k in case_ids]
    if not items:raise ValueError('没有可用样本')
    if any(c['split']!='test' or c['dataset_id']!=ds for c in items):raise ValueError('非独立测试样本')
    return items,version

def read_record(dest,case_id):
    info=read(dest/'index.json')
    if case_id not in info:raise KeyError(case_id)
    with (dest/'predictions.jsonl').open('rb') as f:
        f.seek(info[case_id]['offset'])
        row=json.loads(f.readline())
    if row['case_id']!=case_id:raise ValueError('prediction index stale')
    return row

def append_json(f,row):
    f.write((json.dumps(row,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode('utf-8'))

def execute(ds,scope='candidate',case_ids=None,custom=None,run_id=None,upload=None,progress=None,kind='interactive',variant='baseline'):
    import onnxruntime as ort
    run_id=run_id or rid(ds)
    dest=run_path(run_id)
    dest.mkdir(parents=True,exist_ok=False)
    started=now()
    def log(text):
        with (dest/'run.log').open('a',encoding='utf-8') as f:f.write(f'{now()}  {text}\n')
    rows=[]
    failures=[]
    meta=dict(run_id=run_id,dataset_id=ds,scope=scope,kind=kind,variant=variant,status='running',started_at=started,
              git=revision(),python=platform.python_version(),engine=f'ONNX Runtime {ort.__version__} CPU',
              succeeded=0,failed=0,requested=0)
    log(f'START {ds} scope={scope} run_id={run_id} git={meta["git"]}')
    try:
        m=verify_model(ds,variant)
        p=params(ds,custom,variant)
        batch,version=inputs(ds,scope,case_ids,upload)
        versions={c['dataset_version'] for c in batch}
        if len(versions)!=1:raise ValueError('mixed versions')
        source=next(iter(versions))
        if scope=='extended':
            if ds!='D04' or m['data_version']!=read(ddir(ds)/'splits/quality.json')['version']:
                raise ValueError('扩展评测与原训练快照不一致')
        elif scope!='upload' and ds!='D05' and m['data_version']!=source:raise ValueError('数据快照与基线登记不一致')
        write_lines(dest/'inputs.jsonl',batch)
        meta.update(test_version=version,dataset_version=source,parameters=p,model_name=m['model_name'],
          model_version=m['model_version'],model_hash=m['files']['infer.onnx'],model_assets=m['files'],
          model_train_git=m['train_git'],training_dataset_version=m.get('training_version',m['data_version']),requested=len(batch),
          input_hash=sha(dest/'inputs.jsonl'),subset=case_ids is not None,metrics={})
        dump(dest/'run.json',meta)
        dump(dest/'model.json',m)
        log(f'MODEL {m["model_version"]} dataset={source} test={version} params={json.dumps(p)}')
        engine=model(ds,variant)
        index={}
        with (dest/'predictions.jsonl').open('wb') as f, (dest/'failures.jsonl').open('wb') as fail:
            for i,c in enumerate(batch):
                key=c['case_id']
                if not re.fullmatch('[A-Za-z0-9_.-]+',key):raise ValueError('invalid case identifier')
                try:
                    if scope!='upload':check_integrity(c)
                    path=real_path(c['input_path'])
                    if scope=='upload' and sha(path)!=c['sha256']:raise ValueError('上传文件发生变化')
                    gt=c.get('ground_truth') or {}
                    prediction,art=engine.infer(path,p,c.get('category') or gt.get('category'))
                    row={**c,'prediction':prediction,'artifacts':{},'run_id':run_id,'model_version':m['model_version']}
                    mask=None
                    if ds=='D02':
                        mask=read_mask(real_path(gt['mask_path']) if gt.get('mask_path') else None)
                        maps=dest/'maps'/(key+'.npz')
                        maps.parent.mkdir(exist_ok=True)
                        np.savez_compressed(maps,heat=art['heat'],mask=mask)
                        row['artifacts']=dict(maps=maps.relative_to(dest).as_posix(),maps_sha256=sha(maps))
                    elif ds in ('D04','D05'):
                        signal=dest/'signals'/(key+'.npz')
                        signal.parent.mkdir(exist_ok=True)
                        np.savez_compressed(signal,mel=art['mel'],waveform=np.asarray(art['waveform'],np.float32))
                        row['artifacts']=dict(signal=signal.relative_to(dest).as_posix(),signal_sha256=sha(signal))
                    row['assessment']=per_case(ds,row,art.get('heat'),mask,p.get('localization_iou',.1))
                    entry=dict(offset=f.tell(),label=gt.get('label'),predicted=prediction['label'],
                        score=prediction['score'],problems=row['assessment']['problems'],scenario=c['scenario'],
                        condition=gt.get('condition'),category=gt.get('category'),unit=gt.get('unit'))
                    append_json(f,row)
                    index[key]=entry
                    rows.append(row)
                    log(f"OK {key} label={prediction['label']} score={prediction['score']:.8f} ms={prediction['elapsed_ms']}")
                except Exception as e:
                    exc=dict(case_id=key,type=type(e).__name__,detail=str(e).replace(str(HOME),'<project>')[:350])
                    append_json(fail,exc)
                    failures.append(exc)
                    log('FAIL '+json.dumps(exc,ensure_ascii=False))
                if progress and (i%5==0 or i+1==len(batch)):progress(i+1,len(batch),len(failures))
        dump(dest/'index.json',index)
        metrics=evaluate(ds,rows,dest) if scope!='upload' else {'n':0}
        dump(dest/'metrics.json',metrics)
        meta.update(succeeded=len(rows),failed=len(failures),metrics=metrics,
                    status='failed' if not rows else ('partial' if failures else 'completed'),
                    prediction_hash=sha(dest/'predictions.jsonl'),metrics_hash=sha(dest/'metrics.json'),
                    failure_hash=sha(dest/'failures.jsonl'))
        bad=[]
        for row in rows:
            if row['assessment']['problems']:
                b=record(meta,row,metrics)
                bad.append(b)
                dump(dest/'badcases'/(row['case_id']+'.json'),b)
        write_lines(dest/'badcases.jsonl',bad)
        meta.update(bad_count=len(bad),problem_counts=dict(Counter(v for b in bad for v in b['problem_type'])),
            ended_at=now(),badcase_hash=sha(dest/'badcases.jsonl'))
        make_report(dest,meta,rows,bad)
        dump(dest/'run.json',meta)
        log(f"END status={meta['status']} ok={len(rows)} failed={len(failures)} bad={len(bad)}")
        return meta
    except Exception as e:
        info=str(e).replace(str(HOME),'<project>')[:450]
        meta.update(status='failed',ended_at=now(),error=info,succeeded=len(rows),failed=max(1,meta['requested']-len(rows)))
        dump(dest/'run.json',meta)
        log(f'FATAL {type(e).__name__} {info}')
        raise

def recompute(run_id):
    dest=run_path(run_id)
    meta=read(dest/'run.json')
    required=('input_hash','prediction_hash','metrics_hash','failure_hash','badcase_hash')
    if meta.get('status') not in ('completed','partial','failed') or any(k not in meta for k in required):
        raise ValueError('该实验尚未产生完整预测及指标，请先检查任务状态和日志')
    for f,key in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),('metrics.json','metrics_hash'),
                  ('failures.jsonl','failure_hash'),('badcases.jsonl','badcase_hash')]:
        if sha(dest/f)!=meta[key]:raise ValueError(f'{f} SHA-256 不一致')
    rows=lines(dest/'predictions.jsonl')
    saved=read(dest/'metrics.json')
    if meta['scope']=='upload':
        actual={'n':0}
    else:
        actual=evaluate(meta['dataset_id'],rows,dest)
    ok=actual==saved==meta['metrics'] and len(rows)==meta['succeeded']
    return dict(run_id=run_id,ok=ok,n=len(rows),metrics=actual,source_hash=meta['prediction_hash'],
                metrics_hash=meta['metrics_hash'],checked_at=now())

def baseline():
    """Each frozen scope and task owns one independent file, safe across workers."""
    result={}
    folder=HOME/'experiments'/'baseline_index'
    for path in sorted(folder.glob('*/*.json')):
        record=read(path)
        result.setdefault(path.parent.name,{})[path.stem]=record['run_id']
    return result

def registered(portable=None):
    """Every named assessment with assets present in the expected release."""
    tables={'baseline':baseline()}
    if portable is None:portable=(HOME/'PORTABLE').exists()
    for name,index in [('control','controls.json'),('pilot','pilot.json')]:
        file=HOME/'experiments'/index
        if file.is_file():tables[name]=read(file)
    extra=HOME/'experiments/extended.json'
    if extra.is_file() and not portable:
        for variant,key in read(extra).items():
            tables[variant].setdefault('extended',{})['D04']=key
    for variant,parts in tables.items():
        for scope,group in sorted(parts.items()):
            if portable and scope!='candidate':continue
            for ds,key in sorted(group.items()):
                yield variant,scope,ds,key

def freeze(run_id):
    from os import link
    dest=run_path(run_id)
    m=read(dest/'run.json')
    if m['kind']!='baseline' or m['status']!='completed' or m['subset'] or m['scope']=='extended':
        raise ValueError('not a complete baseline')
    check=recompute(run_id)
    if not check['ok']:raise ValueError('recompute failed')
    target=HOME/'experiments'/'baseline_index'/m['scope']/(m['dataset_id']+'.json')
    target.parent.mkdir(exist_ok=True,parents=True)
    reference={'run_id':run_id,'metrics_hash':check['metrics_hash'],'predictions_hash':check['source_hash']}
    if target.exists():
        if read(target)==reference:return
        raise ValueError('baseline already frozen')
    temp=target.with_suffix('.'+uuid.uuid4().hex+'.tmp')
    try:
        dump(temp,reference)
        # Exclusive create. Do not replace a successful concurrent registration.
        try:
            link(temp,target)
        except FileExistsError:
            if read(target)!=reference:raise ValueError('baseline already frozen')
        except OSError:
            with target.open('x',encoding='utf-8') as f:json.dump(reference,f,indent=2)
    finally:
        temp.unlink(missing_ok=True)

def main():
    import argparse
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest='op',required=True)
    run=sub.add_parser('run')
    run.add_argument('datasets',nargs='+',choices=list(REGISTRY))
    run.add_argument('--scope',choices=['candidate','test','formal','extended'],default='candidate')
    run.add_argument('--freeze',action='store_true')
    flags=run.add_mutually_exclusive_group()
    flags.add_argument('--control',action='store_true')
    flags.add_argument('--pilot',action='store_true')
    check=sub.add_parser('recompute')
    check.add_argument('ids',nargs='*')
    a=ap.parse_args()
    if a.op=='run':
        if (a.pilot or a.control or a.scope=='extended') and a.freeze:raise ValueError('comparison cannot replace baseline')
        for ds in a.datasets:
            mapping=baseline()
            if a.freeze and ds in mapping.get(a.scope,{}):raise ValueError('baseline already frozen')
            def progress(i,n,failed):
                if (i-1)%100==0 or i==n:print(ds,i,n,'failures',failed,now(),flush=True)
            variant='pilot' if a.pilot else 'control' if a.control else 'baseline'
            kind='baseline' if a.freeze else 'cli' if variant=='baseline' else variant
            meta=execute(ds,a.scope,progress=progress,kind=kind,variant=variant)
            print(ds,meta['run_id'],meta['status'],meta['bad_count'],{k:v for k,v in meta['metrics'].items() if not isinstance(v,dict)},flush=True)
            if meta['status']!='completed': raise SystemExit('Unsuccessful tasks, check failures.jsonl')
            if a.freeze:freeze(meta['run_id'])
    else:
        ids=a.ids or [v for _,_,_,v in registered()]
        if not ids:raise SystemExit('No experiments')
        for run_id in ids:
            check=recompute(run_id)
            print(run_id,check['n'],'PASS' if check['ok'] else 'FAIL',check['metrics_hash'])
            if not check['ok']:raise SystemExit(1)

if __name__=='__main__':main()
