
"""Frozen prediction threshold sweep and independent fixed-point inference replay.

See docs/reviews/operating-plan.md for the observed motivation and locked replay point.
Exploratory only. No threshold is recommended or updated by this tool.
"""
from __future__ import annotations
import argparse,sys,bisect,json,math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,ROOT,read,lines,dump,write_csv,save_text,sha,now
from src.evaluation.runner import registered,run_path,recompute,execute
from src.evaluation.metrics import match_one,prf,div
from scripts.run_extended import grouped,bootstrap,score_table

OUT=HOME/'reports/generated/operating'
VARIANTS=('baseline','control','pilot')
SOURCES=(('D01','test'),('D03','test'),('D04','test'),('D04','extended'),('D05','test'))
REPLAY=(('D01','test'),('D03','test'),('D04','extended'),('D05','test'))
FIXED=.5

def require(check,msg):
    if not check:raise ValueError(msg)

def lookup():
    return {(v,d,s):k for v,s,d,k in registered()}

def source(key):
    p=run_path(key)
    m=read(p/'run.json')
    require(m['status']=='completed' and not m['subset'] and m['failed']==0,'not a complete execution')
    for filename,field in [('metrics.json','metrics_hash'),('inputs.jsonl','input_hash'),('predictions.jsonl','prediction_hash')]:
        require(sha(p/filename)==m[field],key+' '+filename)
    return m,lines(p/'predictions.jsonl')

def focus(ds,rows):
    # With greedy confidence ordering, raising the threshold cannot change a retained
    # box's match. A separate real model invocation at 0.50 checks this invariant.
    yes=[];no=[];normal=[];positive=negative=0
    for r in rows:
        pred=r['prediction']
        if ds=='D01':
            n=len(r['ground_truth']['boxes'])
            events,_=match_one(r,all_boxes=True)
            positive+=n
            if not n:
                negative+=1
                if events:normal.append(max(e['confidence'] for e in events))
            for event in events:
                (yes if event['status']=='tp' else no).append(event['confidence'])
        else:
            actual=r['ground_truth']['label']==('NG' if ds=='D03' else 'abnormal')
            positive+=int(actual);negative+=int(not actual)
            (yes if actual else no).append(pred['score'])
    for bag in (yes,no,normal):
        require(all(math.isfinite(x) and 0<=x<=1 for x in bag),'scores out of range')
        bag.sort()
    def above(bag,tau):return len(bag)-bisect.bisect_left(bag,tau)
    def counts(tau):
        tp=above(yes,tau);fp=above(no,tau)
        af=above(normal,tau) if ds=='D01' else fp
        return dict(threshold=tau,**prf(tp,fp,positive-tp),alarm=af,neg=negative,pos=positive,
                    alarm_rate=div(af,negative),miss_rate=div(positive-tp,positive))
    return counts

def grps(ds,rows):
    yield '全部',rows
    if ds not in ('D04','D05'):return
    for k in (['6 dB','0 dB','-6 dB'] if ds=='D04' else ['source','target']):
        yield k,[r for r in rows if r['ground_truth']['condition']==k]

def generate(index):
    allrows=[];records=[]
    for ds,scope in SOURCES:
        for v in VARIANTS:
            key=index[v,ds,scope]
            m,rows=source(key)
            initial=rows[0]['prediction']['threshold']
            require(all(r['prediction']['threshold']==initial for r in rows),'nonconstant threshold')
            grid=sorted(set([i/100 for i in range(int(ds=='D01'),101)]+[initial]))
            for c,batch in grps(ds,rows):
                require(len(batch)>0,'empty group')
                counts=focus(ds,batch)
                prefix=dict(dataset=ds,scope=scope,variant=v,condition=c,run_id=key,
                  model=m['model_version'],n=len(batch),default_threshold=initial)
                at_default=counts(initial)
                if c=='全部':
                    original=m['metrics']
                    require(all(at_default[k]==original[k] for k in ('tp','fp','fn','precision','recall','f1')),key+' changed metrics')
                    require(at_default['alarm']==original['normal_with_fp' if ds=='D01' else 'fp'],key+' alarm mismatch')
                curve=[counts(t) for t in grid]
                allrows.extend({**prefix,**row} for row in curve)
                records.append(dict(**prefix,values=curve,default_index=grid.index(initial),half_index=grid.index(FIXED)))
    write_csv(OUT/'curves.csv',allrows)
    write_csv(OUT/'fixed.csv',[{k:v for k,v in a.items() if k!='values'}|a['values'][a['half_index']] for a in records])
    dump(OUT/'series.json',records)
    template=ROOT/'scripts/templates/operating.html'
    if template.is_file():
        payload=json.dumps(records,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
        save_text(OUT/'index.html',template.read_text(encoding='utf8').replace('__QC_SERIES__',payload))
    return records

def matched(a,b,ds):
    require((a['case_id'],a['sha256'],a['ground_truth'])==(b['case_id'],b['sha256'],b['ground_truth']),'case changed')
    p=a['prediction'];q=b['prediction']
    require(q['threshold']==FIXED,'incorrect operating point')
    if ds=='D01':
        boxes=[x for x in p['boxes'] if x['confidence']>=FIXED]
        require(p['boxes']==q['boxes'] and q['detections']==len(boxes),'retained candidate differences')
        predicted='defect' if boxes else 'normal'
    else:
        good,bad=('OK','NG') if ds=='D03' else ('normal','abnormal')
        predicted=bad if p['score']>=FIXED else good
    require(predicted==q['label'],'flag mismatch')
    return abs(p['score']-q['score'])

def replay(index):
    path=OUT/'replay.json'
    known=read(path) if path.is_file() else {}
    for ds,scope in REPLAY:
        tag=ds+'/'+scope
        src=index['pilot',ds,scope]
        orig,a=source(src)
        arg={'confidence' if ds=='D01' else 'threshold':FIXED}
        if tag in known:
            key=known[tag]['run_id']
        else:
            def step(i,n,f):
                if (i-1)%300==0 or i==n: print(now(),tag,i,n,f,flush=True)
            key=execute(ds,scope,custom=arg,progress=step,kind='sensitivity',variant='pilot')['run_id']
        test,b=source(key)
        require(test['parameters']==orig['parameters']|arg and test['model_assets']==orig['model_assets']
            and test['input_hash']==orig['input_hash'] and len(a)==len(b),'mismatched experiments')
        gaps=[matched(x,y,ds) for x,y in zip(a,b)]
        require(max(gaps)<=1e-5,'score not reproducible')
        counts=focus(ds,a)(FIXED)
        require(all(counts[k]==test['metrics'][k] for k in ('tp','fp','fn','precision','recall','f1')),'sweep differs from re-evaluation')
        require(recompute(key)['ok'],'cannot recompute '+key)
        known[tag]=dict(original=src,run_id=key,n=len(b),threshold=FIXED,variant='pilot',git=test['git'],
            max_score_delta=max(gaps),decision_changes_vs_curve=0,metrics_agree=True,
            counts=counts,sha256=test['prediction_hash'],source_sha256=orig['prediction_hash'])
        dump(path,known)
        print(now(),tag,known[tag],flush=True)
    return known

def extra(index):
    folder=HOME/'reports/generated/extended'
    m,rows=source(index['pilot','D04','extended'])
    old,original=source(index['pilot','D04','test'])
    first,baseline=source(index['baseline','D04','extended'])
    require(first['input_hash']==m['input_hash'] and old['model_assets']==m['model_assets']
        and old['parameters']==m['parameters'],'unmatched comparisons')
    base=grouped(baseline);test=grouped(rows)
    require(len(test)==1138 and len(original)==576,'unexpected population')
    overlap={r['case_id']:r for r in rows if r['baseline_member']}
    require(set(overlap)=={r['case_id'] for r in original},'different cases')
    gaps=[]
    for r in original:
        x=overlap[r['case_id']]
        require(x['sha256']==r['sha256'] and x['ground_truth']==r['ground_truth'] and
                x['prediction']['label']==r['prediction']['label'],'changes in replay')
        gaps.append(abs(x['prediction']['score']-r['prediction']['score']))
    require(max(gaps)<=1e-5,'score drift')
    intervals=bootstrap(base,test,1000)
    for r in intervals:r['method']=r['method'].replace('control','pilot')
    metrics=score_table(rows,'pilot')
    write_csv(folder/'pilot_bootstrap.csv',intervals)
    write_csv(folder/'pilot_metrics.csv',metrics)
    summary=dict(run_id=m['run_id'],threshold=m['parameters']['threshold'],original=old['run_id'],
            baseline=first['run_id'],overlap=len(gaps),max_abs_error=max(gaps),intervals=intervals,metrics=metrics)
    dump(folder/'pilot.json',summary)
    print('pilot mixtures',len(overlap),max(gaps),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',action='store_true')
    p.add_argument('--curves-only',action='store_true')
    args=p.parse_args()
    index=lookup()
    data=generate(index)
    if not args.curves_only:extra(index)
    if args.replay:replay(index)
    print('series',len(data),'points',sum(len(r['values']) for r in data),flush=True)
if __name__=='__main__':main()
