"""Recompute the full frozen collection from either the complete project or the compact Evidence tree.

QC_HOME must point to the tree containing experiments/release.json. Training corpora, personal
data, screenshots and external libraries beyond the embedded inference runtime are not required.
"""
from __future__ import annotations
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,read,sha,now
from src.evaluation.runner import registered,run_path,recompute
from scripts.paired_probes import recompute as verify_probes

def check(guard,context):
    if not guard:raise ValueError(context)

def rows(index,registry):
    registry=list(registry)
    entries={(v,d,s):run for v,s,d,run in registry}
    ordered={'/'.join(k):key for k,key in entries.items()}
    check(len(registry)==len(ordered)==len(set(ordered.values()))==33 and set(ordered)==set(index),
          'expected 33 unique registered experiments')
    check(sum(r['n'] for r in index.values())==26592,'unexpected prediction count')
    for label,key in ordered.items():
        check(index[label]['id']==key,'wrong run identifier '+key)
        yield label,key,index[label]

def main():
    lock=HOME/'experiments/release.json'
    check(lock.is_file(),'Full experiment evidence was not found. Choose the complete delivery.')
    index=read(lock)['experiments']
    print('工单 02　冻结指标复算　',now(),flush=True)
    print('清单 SHA-256',sha(lock),flush=True)
    results=[]
    for i,(label,key,entry) in enumerate(rows(index,registered()),1):
        path=run_path(key)
        for name,digest in entry['sha256'].items():
            check(Path(name).name==name and sha(path/name)==digest,'changed file '+key+'/'+name)
        meta=read(path/'run.json')
        check(meta['run_id']==key and meta['status']=='completed' and meta['git']==entry['commit'] and
              meta['model_version']==entry['model'] and meta['test_version']==entry['version'],key+' metadata')
        result=recompute(key)
        check(result['ok'] and result['n']==entry['n'],key+' recomputation failed')
        results.append(result['n'])
        print(f'PASS {i:02d}/33　{label:24s}　{key}　{result["n"]:4d} 行',flush=True)
    probe=HOME/'reports/generated/paired_probes'
    verify_probes(probe)
    print(f'全部一致　{len(results)} 组，{sum(results):,} 行预测。不同实验包含重复输入。',now(),flush=True)

if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError,TypeError) as e:
        print('复算未通过，请核对解压目录和文件清单。',type(e).__name__,str(e)[:350],file=sys.stderr)
        raise SystemExit(1)
