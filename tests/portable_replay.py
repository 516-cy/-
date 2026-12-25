"""Exercise all candidate models over the loopback API on a disposable, freshly extracted ZIP.

This creates 15 real candidate tasks. No review decisions or uploads are written. Always
point --port at that copy's running launcher, and --out at a new separate directory.
"""
from __future__ import annotations
import sys,time,urllib.request,json,hashlib,argparse
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ROOT,GOLD,now,sha,lines,read,dump,write_csv,hash_obj,revision,safe_child
from src.evaluation.runner import registered,run_path
from scripts.compare_rebuild import record,deltas

def require(ok,message):
    if not ok:raise ValueError(message)

def layers(a,b,x,y):
    out=[]
    for k in ('maps','signal'):
        arg=x['artifacts']
        if k not in arg:continue
        paths=[]
        for parent,item in [(a,x),(b,y)]:
            info=item['artifacts']
            file=safe_child(parent,info[k])
            require(sha(file)==info[k+'_sha256'],'layer hash '+k)
            paths.append(file)
        with np.load(paths[0],allow_pickle=False) as first,np.load(paths[1],allow_pickle=False) as second:
            require(set(first.files)==set(second.files),'layer field mismatch')
            for field in first.files:
                u,v=first[field],second[field]
                require(u.shape==v.shape and u.dtype==v.dtype,'array specification differs')
                gap=float(np.max(np.abs(u.astype(np.float64)-v.astype(np.float64))))
                out.append((field,gap))
    return out

def client(port):
    require(1<=port<=65535,'invalid port')
    start='http://127.0.0.1:'+str(port)+'/'
    expected=(HOME/'runtime/server-url.txt').read_text(encoding='ascii').strip()
    require(start==expected,'port or asset root differs')
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    def query(route,payload=None,binary=False):
        require(route.startswith(('health','runs/','tasks','review')) and '..' not in route,'request route')
        data=json.dumps(payload).encode('utf8') if payload is not None else None
        url=start+'api/'+route
        req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
        with opener.open(req,timeout=120) as response:
            require(response.url==url and response.status==(202 if route=='tasks' and data else 200),'unexpected status')
            return response.read() if binary else json.load(response)
    return query

def logstats(metric_rows,group,identity):
    return dict(**identity,n=len(group),scalars=len(metric_rows),label_changes=sum(x['changed_label'] for x in group),
                assessment_changes=sum(x['changed_assessment'] for x in group),different_outputs=sum(x['changed_output'] for x in group),
                max_score_delta=max(x['score_gap'] for x in group),max_metric_delta=max(x['absolute_change'] for x in metric_rows),
                array_components=sum(x['components'] for x in group),max_layer_delta=max(x['max_layer_delta'] for x in group))

def main(port,out):
    out=out.resolve()
    require(HOME==ROOT and (HOME/'PORTABLE').is_file(),'requires the candidate edition run from its own folder')
    require(not out.is_relative_to(ROOT) and not out.exists(),'new external evidence folder required')
    get=client(port)
    configs=list(registered())
    require(len(configs)==15 and all(r[1]=='candidate' for r in configs),'requires all 15 frozen candidate runs')
    health=get('health')
    require(health['service']=='industrial-qc-mvp' and health['portable'] and health['git']==revision(),'unmatched server')
    require(not get('review')['last'] and get('review/checklist')['events']==0,'use a clean testing copy')
    require(not any(x['status'] in ('queued','running') for x in get('tasks')),'unfinished tasks')
    summary=dict(git=revision(),started_at=now(),service=health,manifest=sha(GOLD/'manifest.jsonl'),task_records=[],
                 status='running',scope='candidate',source_python=set(),portable_python=sys.version.split()[0])
    out.mkdir(parents=True)
    observations=[];metrics=[]
    counts={'D01':120,'D02':150,'D03':120,'D04':120,'D05':60}
    for version,scope,ds,run in configs:
        a=run_path(run);m=read(a/'run.json')
        summary['source_python'].add(m['python'])
        require(m['succeeded']==counts[ds] and m['status']=='completed' and not m['subset'],'missing original')
        request=dict(dataset_id=ds,scope=scope,variant=version,model_version=m['model_version'],parameters={})
        job=get('tasks',request)
        key=job['task_id'];b=run_path(key)
        require(job['requested']==counts[ds] and key!=run,'wrong API task')
        print(now(),'submitted',run,'=>',key,version,flush=True)
        deadline=time.monotonic()+480
        while True:
            state=get('tasks/'+key)
            if state['status'] not in ('running','queued'):break
            require(time.monotonic()<deadline,'timeout '+key)
            time.sleep(.45)
        require(state['status']=='completed' and state['done']==counts[ds] and not state['failed'],'task failed '+key)
        n=get('runs/'+key)['meta']
        require(n==read(b/'run.json') and n['git']==health['git'] and not n['subset'],'metadata mismatch')
        for field in ['parameters','input_hash','model_assets','model_version','test_version','dataset_version','succeeded','failed']:
            require(m[field]==n[field],field+' differs '+key)
        for location,info in [(a,m),(b,n)]:
            for file,attr in [('predictions.jsonl','prediction_hash'),('metrics.json','metrics_hash'),('inputs.jsonl','input_hash')]:
                require(sha(location/file)==info[attr],'hash mismatch '+info['run_id'])
        rep=get('runs/'+key+'/files/report.html',binary=True)
        require(hashlib.sha256(rep).hexdigest()==sha(b/'report.html') and key.encode() in rep,'report mismatch')
        require(get('runs/'+key+'/recompute',{})['ok'],'reported metrics failed to replay')
        left=lines(a/'predictions.jsonl');right=lines(b/'predictions.jsonl')
        require(len(left)==len(right)==counts[ds],'wrong sample count')
        group=[];metric=[]
        identity=dict(dataset=ds,variant=version,model=m['model_version'],original=run,new=key)
        for x,y in zip(left,right):
            require(all(x[k]==y[k] for k in ('case_id','sha256','ground_truth','expected_output','model_version')),'input data mismatch')
            p,q=record(x),record(y)
            parts=layers(a,b,x,y)
            group.append(dict(**identity,case=x['case_id'],anchor=x['sha256'],first=p['score'],repeat=q['score'],
                   score_gap=abs(p['score']-q['score']),changed_label=p['label']!=q['label'],changed_output=p!=q,
                   changed_assessment=x['assessment']!=y['assessment'],components=len(parts),
                   max_layer_delta=max([val for field,val in parts],default=0.0),
                   original_sha256=hash_obj(p),repeat_sha256=hash_obj(q)))
        for name,l,r,gap in deltas(m['metrics'],n['metrics']):
            metric.append(dict(**identity,field=name,first=l,repeat=r,absolute_change=gap))
        observations.extend(group);metrics.extend(metric)
        row=logstats(metric,group,identity)
        summary['task_records'].append(dict(**row,new_outputs=n['prediction_hash'],new_metrics=n['metrics_hash'],
                 started=n['started_at'],ended=n['ended_at'],input_sha256=n['input_hash'],report_sha256=sha(b/'report.html')))
        for file in ['run.json','model.json','run.log','predictions.jsonl','metrics.json','report.html','failures.jsonl']:
            target=out/key/file;target.parent.mkdir(exist_ok=True)
            target.write_bytes((b/file).read_bytes())
        print(now(),key,'completed',len(group),'rows, max delta',row['max_score_delta'],'decisions',row['label_changes'],flush=True)
    overview=logstats(metrics,observations,{})
    require(overview['n']==1710 and len({r['new'] for r in observations})==15,'incomplete replay')
    require(not get('review')['last'] and get('review/checklist')['events']==0,'review state changed')
    write_csv(out/'sample_comparison.csv',observations)
    write_csv(out/'metric_comparison.csv',metrics)
    write_csv(out/'tasks.csv',summary['task_records'])
    exact=not any(overview[field] for field in ('label_changes','assessment_changes','different_outputs','max_score_delta','max_metric_delta','max_layer_delta'))
    summary.update(overview,source_python=sorted(summary['source_python']),finished_at=now(),status='complete',identical=exact,
                   reference_scope='All registered candidate predictions. Time and identifiers excluded. Layer arrays compared as decoded numeric values.')
    dump(out/'summary.json',summary)
    print('aggregate',overview,flush=True)
    if not exact:raise SystemExit(1)

if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--port',type=int,required=True)
    a.add_argument('--out',type=Path,required=True)
    o=a.parse_args();main(o.port,o.out)
