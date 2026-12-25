
"""Run the two registered versions on every id_06 archive member, without changing v1."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import sys, argparse
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME, SEED, read, lines, dump, write_csv, now, sha
from src.evaluation.runner import execute, run_path, recompute, baseline
from src.evaluation.metrics import binary, rank_metrics
from src.evaluation.compare import compare
from src.inference import verify_model

DEST=HOME/'reports/generated/extended'
INDEX=HOME/'experiments/extended.json'
CONDITIONS=('6 dB','0 dB','-6 dB')
VARIANTS=('baseline','control')

def grouped(rows):
    groups=defaultdict(dict)
    for row in rows:
        g=row['ground_truth']
        key=g['recording_key']
        mix=g['condition']
        if mix in groups[key] or g['unit']!='id_06': raise ValueError('not a distinct held-out mixture')
        groups[key][mix]=row
    for group in groups.values():
        if (set(group)!=set(CONDITIONS) or len({i['ground_truth']['label'] for i in group.values()})!=1
            or len({i['baseline_member'] for i in group.values()})!=1):
            raise ValueError('inconsistent labels, sampling or combinations')
    return dict(sorted(groups.items()))

def score_table(rows,variant):
    table=[]
    for population,inc in [('full',None),('v1',True),('additional',False)]:
        base=[x for x in rows if inc is None or x['baseline_member']==inc]
        for cond in ('pooled',*CONDITIONS):
            use=[r for r in base if cond=='pooled' or r['ground_truth']['condition']==cond]
            if not use: continue
            metrics=binary(use,'abnormal')
            table.append(dict(variant=variant,population=population,condition=cond,
                         distinct_keys=len({r['ground_truth']['recording_key'] for r in use}),**metrics))
    return table

def bootstrap(a,b,n=1000):
    """Paired, class-stratified bootstrap of source identifiers across all three mixtures.
    Conditional on this particular machine. Not a confidence statement about unseen units.
    """
    if list(a)!=list(b):raise ValueError('id mismatch')
    y=np.array([g[CONDITIONS[0]]['ground_truth']['label']=='abnormal' for g in a.values()])
    scores=[np.array([[g[c]['prediction']['score'] for c in CONDITIONS] for g in batch.values()]) for batch in (a,b)]
    rng=np.random.default_rng(SEED)
    cls=[np.flatnonzero(y==label) for label in (False,True)]
    if min(map(len,cls))<2:raise ValueError('too few independent identifiers for resampling')
    data=defaultdict(list)
    for i in range(n+1):
        idx=np.arange(len(y)) if i==0 else np.concatenate([rng.choice(j,size=len(j),replace=True) for j in cls])
        for c,cond in enumerate((*CONDITIONS,'pooled')):
            lab=y[idx] if c<3 else np.repeat(y[idx],3)
            result=[rank_metrics(lab,x[idx,c] if c<3 else x[idx].ravel()) for x in scores]
            for key in ['auroc','auprc']:
                s,t=result[0][key],result[1][key]
                for name,val in [('baseline',s),('control',t),('control_minus_baseline',t-s)]:
                    data[(cond,key,name)].append(val)
    result=[]
    for (cond,metric,name),vals in data.items():
        lo,hi=np.quantile(vals[1:],[.025,.975]).tolist()
        result.append(dict(condition=cond,metric=metric,method=name,value=vals[0],p025=lo,p975=hi,
                    resamples=n,seed=SEED,n_keys=len(y)))
    return result

def process(keys,repeats=1000):
    pairs={};m_rows=[];checks={}
    for variant in VARIANTS:
        key=keys[variant]
        dest=run_path(key)
        m=read(dest/'run.json')
        card=verify_model('D04',variant)
        if (m['dataset_id']!='D04' or m['scope']!='extended' or m['status']!='completed'
            or m['variant']!=variant or m['subset'] or m['model_assets']!=card['files']
            or m['model_version']!=card['model_version'] or m['succeeded']!=3414):
            raise ValueError('expected complete extension using registered model')
        proof=recompute(key)
        if not proof['ok']:raise ValueError('stored metrics not reproducible')
        refid=baseline()['test']['D04'] if variant=='baseline' else read(HOME/'experiments/controls.json')['test']['D04']
        old=run_path(refid)
        ref=read(old/'run.json')
        if (ref['parameters']!=m['parameters'] or ref['model_hash']!=m['model_hash']
                or sha(old/'predictions.jsonl')!=ref['prediction_hash']):raise ValueError('frozen original changed')
        old_preds={r['case_id']:r for r in lines(old/'predictions.jsonl')}
        rows=lines(dest/'predictions.jsonl')
        overlap={r['case_id']:r for r in rows if r['baseline_member']}
        if set(overlap)!=set(old_preds) or len(overlap)!=576:raise ValueError('original population cannot be reconstructed')
        deltas=[]
        for cid,x in overlap.items():
            full=old_preds[cid]
            if (x['sha256']!=full['sha256'] or x['ground_truth']!=full['ground_truth'] or
                x['prediction']['label']!=full['prediction']['label']):raise ValueError('inconsistent input or decision '+cid)
            deltas.append(abs(full['prediction']['score']-x['prediction']['score']))
        if max(deltas)>1e-5:raise ValueError('replayed score outside tolerance')
        pairs[variant]=grouped(rows)
        if len(pairs[variant])!=1138:raise ValueError('unexpected identifier count')
        m_rows.extend(score_table(rows,variant))
        checks[variant]=dict(run_id=key,original=refid,overlap=len(overlap),max_abs_error=max(deltas),
                    prediction_sha256=m['prediction_hash'],recompute=proof['ok'],version=m['test_version'])
        print(variant,checks[variant],flush=True)
    joint=compare(keys['baseline'],keys['control'])
    dump(DEST/'compare.json',joint)
    write_csv(DEST/'metrics.csv',m_rows)
    output=[];counts=Counter()
    for key,sample in pairs['baseline'].items():
        ref=sample[CONDITIONS[0]]
        y=ref['ground_truth']['label']
        row=dict(recording_key=key,ground_truth=y,in_original=ref['baseline_member'])
        for variant in VARIANTS:
            g=pairs[variant][key]
            labels=[]
            for c,keycode in zip(CONDITIONS,('plus6','zero','minus6')):
                p=g[c]['prediction']
                labels.append(p['label'])
                row[keycode+'_id']=g[c]['case_id']
                row[variant+'_'+keycode+'_score']=p['score']
                row[variant+'_'+keycode+'_decision']=p['label']
            changed=len(set(labels))>1
            row[variant+'_changed']=changed
            counts[variant+'_'+y+'_changed']+=int(changed)
            counts[variant+'_'+y+'_total']+=1
            counts[variant+'_'+y+'_plus6_correct_minus6_wrong']+=int(labels[0]==y and labels[2]!=y)
            counts[variant+'_'+y+'_plus6_wrong_minus6_correct']+=int(labels[0]!=y and labels[2]==y)
        output.append(row)
    write_csv(DEST/'paired_scores.csv',output)
    intervals=bootstrap(pairs['baseline'],pairs['control'],repeats)
    write_csv(DEST/'cluster_bootstrap.csv',intervals)
    details=dict(checked=checks,counts=dict(counts),classification=joint['counts'],metrics=m_rows,intervals=intervals,
        limitations='按机组、类别与同名文件编号配对，未取得物理事件独立性的证明。区间只刻画 id_06 内编号抽样，不覆盖外部机组或其他采集批次。')
    dump(DEST/'summary.json',details)
    if INDEX.exists() and read(INDEX)!=keys:raise ValueError('registry exists, refusing to replace')
    if not INDEX.exists():dump(INDEX,keys)
    print('PASS',keys,dict(counts),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline')
    p.add_argument('--control')
    a=p.parse_args()
    keys=read(INDEX) if INDEX.is_file() else {}
    for variant in VARIANTS:
        supplied=getattr(a,variant)
        if supplied:
            if keys.get(variant,supplied)!=supplied:raise ValueError('extension already frozen')
            keys[variant]=supplied
        if variant in keys: continue
        def progress(i,n,f):
            if (i-1)%200==0 or i==n:print(now(),variant,i,n,'failed',f,flush=True)
        meta=execute('D04','extended',variant=variant,kind=variant,progress=progress)
        print(meta['run_id'],meta['status'],flush=True)
        if meta['status']!='completed':raise ValueError(meta['status'])
        keys[variant]=meta['run_id']
    process(keys)

if __name__=='__main__':main()
