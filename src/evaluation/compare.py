"""Compare exactly matched runs; changes count per sample, not per box."""
from __future__ import annotations
from collections import Counter
from src.common import sha,read,lines
from src.evaluation.runner import run_path
from src.evaluation.report import KEYS

def paired_counts(a,b):
    if set(a)!=set(b):raise ValueError('两份样本编号不一致')
    groups={k:[] for k in ('fixed','new','both','clean')}
    for k,row in a.items():
        other=b[k]
        if row['label']!=other['label'] or row['label'] is None:
            raise ValueError('无真值或两次真值不一致')
        p=bool(row['problems']);q=bool(other['problems'])
        name=('both' if q else 'fixed') if p else ('new' if q else 'clean')
        groups[name].append(k)
    return groups

def compare(first,second):
    a,b=run_path(first),run_path(second)
    m,n=read(a/'run.json'),read(b/'run.json')
    if first==second or any(m.get(k)!=n.get(k) for k in ['dataset_id','dataset_version','scope','test_version','input_hash']):
        raise ValueError('对比要求不同实验，且输入、范围、版本与标注完全一致')
    tables=[]
    for d,t in [(a,m),(b,n)]:
        if t['status']!='completed' or t['scope']=='upload':raise ValueError('仅支持已完成且有真值的实验')
        for filename,key in [('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash'),('metrics.json','metrics_hash')]:
            if sha(d/filename)!=t[key]:raise ValueError('文件校验失败 '+filename)
        if read(d/'metrics.json')!=t['metrics']:raise ValueError('指标快照不一致')
        rows=lines(d/'predictions.jsonl')
        mapping={r['case_id']:{'label':r['ground_truth']['label'],'problems':r['assessment']['problems']} for r in rows}
        if len(mapping)!=len(rows) or len(rows)!=t['requested'] or t['bad_count']!=sum(bool(v['problems']) for v in mapping.values()):
            raise ValueError('预测行与实验汇总不一致')
        tables.append(mapping)
    groups=paired_counts(*tables)
    keys=KEYS[m['dataset_id']]+[k for k in ('tp','fp','fn','tn') if k in m['metrics']]
    delta=[]
    for key in keys:
        x=m['metrics'].get(key);y=n['metrics'].get(key)
        delta.append({'key':key,'first':x,'second':y,'difference':None if x is None or y is None else y-x})
    def desc(t):
        return {k:t[k] for k in ['run_id','model_name','model_version','bad_count','parameters','started_at','problem_counts']}
    return dict(dataset=m['dataset_id'],dataset_version=m['dataset_version'],test_version=m['test_version'],scope=m['scope'],
        n=m['succeeded'],input_hash=m['input_hash'],first=desc(m),second=desc(n),metrics=delta,
        counts={k:len(v) for k,v in groups.items()},samples=groups)
