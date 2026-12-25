"""Post-hoc evidence for TC09 and TC14. Never changes weights, registry or acceptance records.

Uses the existing ONNX models and the existing fixed splits. The --recompute
mode checks files, anchors and summaries without opening an original or a model.
See docs/reviews/paired-probes-plan.md for limitations and the pre-set protocol.
"""
from __future__ import annotations
import sys, json, hashlib, math, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.common import HOME,RUNS,real_path,read,lines,sha,write_csv,dump,write_lines,revision,now,ddir
from src.evaluation.metrics import rectangles_iou,rank_metrics,prf,match_one
from src.evaluation.runner import registered,run_path
from src.audio.wav import pcm
from src.audio.features import logmel,normalize

VERSIONS=('baseline','control','pilot')
CHANNELS=tuple(map(str,range(8)))+('median',)
CONDITIONS=('all','6 dB','0 dB','-6 dB')

def require(condition,detail):
    if not condition:raise ValueError(detail)

def source(ds,scope):
    data={};info={}
    for v,area,d,key in registered():
        if area!=scope or ds!=d:continue
        where=run_path(key)
        m=read(where/'run.json')
        require(m['status']=='completed' and m['run_id']==key and m['dataset_id']==ds and
                m['scope']==area and sha(where/'predictions.jsonl')==m['prediction_hash'],key)
        rows=lines(where/'predictions.jsonl')
        group={r['sample_id']:r for r in rows}
        require(len(group)==len(rows)==m['succeeded'] and all(
            r['model_version']==m['model_version'] and r['run_id']==key and r['split']=='test'
            for r in rows),'invalid source '+key)
        data[v]=group
        info[v]={k:m[k] for k in ['run_id','model_version','model_assets','prediction_hash','parameters']}
    require(set(data)==set(VERSIONS) and all(set(data[v])==set(data['baseline']) for v in VERSIONS),'unpaired versions')
    for k,r in data['baseline'].items():
        require(all(data[v][k]['sha256']==r['sha256'] and data[v][k]['ground_truth']==r['ground_truth']
                 for v in VERSIONS),'label or file changed '+k)
    return data,info

def patch_error(diff,bounds):
    x,y,w,h=bounds
    x1=max(0,math.floor(x));x2=min(diff.shape[1],math.ceil(w))
    y1=max(0,math.floor(y));y2=min(diff.shape[0],math.ceil(h))
    require(x1<x2 and y1<y2,'empty rectangle')
    return float(diff[y1:y2,x1:x2].mean())

def nearby(b,boxes,same=False):
    return max(((rectangles_iou(b['bbox'],g['bbox']),i) for i,g in enumerate(boxes)
                if not same or g['class']==b['class']),default=(0.,None))

def visible(row):
    pred=row['prediction']
    return [b for b in pred['boxes'] if b['confidence']>=pred['threshold']]

def boards(out):
    data,info=source('D01','test')
    pairs=defaultdict(dict)
    for r in lines(ddir('D01')/'splits/test.jsonl'):
        require(r['split']=='test' and r['label'] not in pairs[r['pair_id']],'bad pair')
        require(data['baseline'][r['sample_id']]['sha256']==r['sha256'],'board manifest')
        pairs[r['pair_id']][r['label']]=r['sample_id']
    require(len(pairs)==332 and len(data['baseline'])==664,'board count')
    refs=[];gt=[];example={};keys=[]
    for pair,ids in sorted(pairs.items()):
        ref,test=[data['baseline'][ids[z]] for z in ('normal','defect')]
        require(ref['group_id']==test['group_id'] and not ref['ground_truth']['boxes'] and
                test['ground_truth']['boxes'] and ref['sha256']!=test['sha256'],'invalid pair '+pair)
        im=[]
        for r in (ref,test):
            path=real_path(r['input_path'])
            require(sha(path)==r['sha256'],'changed board')
            with Image.open(path) as pic:im.append(np.asarray(pic.convert('L'),dtype=np.int16))
        require(im[0].shape==im[1].shape==(640,640),'unexpected geometry')
        delta=np.abs(im[0]-im[1])
        truth=test['ground_truth']['boxes']
        meta=dict(pair=pair,group=ref['group_id'],reference=ref['case_id'],inspection=test['case_id'])
        keys.append(dict(**meta,reference_sha256=ref['sha256'],inspection_sha256=test['sha256'],
                         annotation_sha256=test['annotation_sha256']))
        for j,b in enumerate(truth):
            gt.append(dict(**meta,index=j,label=b['class'],bbox=b['bbox'],gray_mae=patch_error(delta,b['bbox'])))
        for v,group in data.items():
            a=group[ids['normal']];b=group[ids['defect']]
            left=visible(a);right=visible(b)
            events,_=match_one(b)
            require(len(events)==len(right) and [e['confidence'] for e in events]==[p['confidence'] for p in right],
                    'proposal order differs')
            for i,q in enumerate(left):
                ov,j=nearby(q,right,True);og,k=nearby(q,truth)
                refs.append(dict(**meta,variant=v,index=i,label=q['class'],bbox=q['bbox'],
                   confidence=q['confidence'],gray_mae=patch_error(delta,q['bbox']),same_class_iou=ov,
                   repeated=ov>=.5,other_index=j if ov>=.5 else None,
                   other_assessment=events[j]['status'] if ov>=.5 else None,
                   nearest_truth_iou=og,nearest_truth_label=truth[k]['class'] if og>0 else None))
            if pair=='12000001':
                example[v]=dict(reference=left,inspection=right,truth=truth,threshold=a['prediction']['threshold'],
                                 rows=[r for r in refs if r['pair']==pair and r['variant']==v])
    require(len(gt)==2095 and len(example)==3,'fixed examples not available')
    write_csv(out/'board_pairs.csv',keys)
    for name,items in [('reference_fp',refs),('inspection_gt',gt)]:
        write_lines(out/(name+'.jsonl'),items)
        write_csv(out/(name+'.csv'),items)
    dump(out/'tc09.json',example)
    return info

def board_summary(refs,gt):
    keys={r['pair'] for r in gt}
    require(len(keys)==332 and len(gt)==2095 and all(r['pair'] in keys for r in refs),'board sample count')
    out=[]
    for v in VERSIONS:
        for group in ['all',*sorted({r['group'] for r in gt})]:
            a=[r for r in refs if r['variant']==v and (group=='all' or r['group']==group)]
            b=[r for r in gt if group=='all' or r['group']==group]
            out.append(dict(variant=v,group=group,pairs=len(set(x['pair'] for x in b)),
                references_with_fp=len(set(x['pair'] for x in a)),fp_boxes=len(a),
                repeated=sum(r['same_class_iou']>=.5 for r in a),
                repeated_not_tp=sum(r['repeated'] and r['other_assessment']!='tp' for r in a),
                over_annotation=sum(r['nearest_truth_iou']>=.5 for r in a),
                median_fp_gray_mae=float(np.median([r['gray_mae'] for r in a])) if a else None,
                annotated_boxes=len(b),median_gt_gray_mae=float(np.median([r['gray_mae'] for r in b]))))
    return out

def scores(raw,models):
    sr,signal=pcm(raw)
    require(signal.shape==(160000,8) and sr==16000,'expected 8 simultaneous channels')
    result={k:[] for k in models}
    for c in range(8):
        mel=logmel(signal[:,c].astype(np.float32)/32768.)
        for v,m in models.items():
            x=normalize(mel,m.stats)
            logit=float(m.run(x[None,None])[0])
            result[v].append(1/(1+math.exp(-max(-80,min(80,logit)))))
    return result

def check_channels(channel_scores,anchor,threshold):
    require(len(channel_scores)==8 and all(0<=s<=1 for s in channel_scores),'invalid channel scores')
    gap=abs(channel_scores[0]-anchor)
    require(gap<=1e-5 and (channel_scores[0]>=threshold)==(anchor>=threshold),'channel 0 mismatch')
    return gap

def audio(out,limit=None):
    from src.inference import model
    data,info=source('D04','extended')
    nets={v:model('D04',v) for v in VERSIONS}
    require(all(info[v]['model_assets']==nets[v].meta['files'] and
                info[v]['model_version']==nets[v].meta['model_version'] and
                info[v]['parameters']['channel']==0 for v in VERSIONS),'changed model')
    ref=data['baseline']
    require(len(ref)==3414,'expected full holdout')
    with (out/'channel_scores.jsonl').open('x',encoding='utf8') as f:
        for i,(sample,r) in enumerate(sorted(ref.items()),1):
            g=r['ground_truth'];payload=real_path(r['input_path']).read_bytes()
            require(g['unit']=='id_06' and g['channels']==8 and hashlib.sha256(payload).hexdigest()==r['sha256'],
                    'changed sound '+sample)
            results=scores(payload,nets)
            for v,values in results.items():
                p=data[v][sample]['prediction']
                require(p['threshold']==info[v]['parameters']['threshold'],'changed threshold')
                gap=check_channels(values,p['score'],p['threshold'])
                item=dict(case_id=r['case_id'],input_sha256=r['sha256'],recording_key=g['recording_key'],
                  condition=g['condition'],label=g['label'],in_test=r['baseline_member'],variant=v,
                  run_id=info[v]['run_id'],threshold=p['threshold'],original=p['score'],delta=gap,scores=values)
                f.write(json.dumps(item,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
            if i%100==0 or i==len(ref) or i==1:
                f.flush()
                print(now(),i,'of',len(ref),'recordings',flush=True)
            if limit and i>=limit:break
    return info

def channel_summary(rows):
    stats=[];case=[]
    for v in VERSIONS:
        group=[r for r in rows if r['variant']==v]
        require(len(group)==len({r['case_id'] for r in group})==3414,'unexpected sound set')
        require(len(set(r['threshold'] for r in group))==1,'threshold is not fixed')
        for r in group:
            check_channels(r['scores'],r['original'],r['threshold'])
            if r['condition']=='6 dB' and r['recording_key'].endswith('/00000000'):
                case.append(r)
        for scope,subset in [('extended',group),('test',[r for r in group if r['in_test']])]:
            require(len(subset)==(576 if scope=='test' else 3414),'incomplete cohort')
            for level in CONDITIONS:
                batch=[r for r in subset if level=='all' or r['condition']==level]
                flags=np.array([r['label']=='abnormal' for r in batch],bool)
                matrix=np.array([r['scores'] for r in batch])
                require(len(batch)==len(subset)//(1 if level=='all' else 3),'missing sound condition')
                combined=np.column_stack([matrix,np.median(matrix,1)])
                for idx,c in enumerate(CHANNELS):
                    s=combined[:,idx];ranking=rank_metrics(flags,s)
                    for mode,cut in [('original',group[0]['threshold']),('0.50',.5)]:
                        predicted=s>=cut
                        tn=int((~predicted&~flags).sum())
                        stats.append(dict(variant=v,scope=scope,condition=level,channel=c,mode=mode,
                            threshold=cut,n=len(batch),tn=tn,different_from_first=int((predicted!=(matrix[:,0]>=cut)).sum()),
                            **prf((predicted&flags).sum(),(predicted&~flags).sum(),(~predicted&flags).sum()),**ranking))
    require(len(case)==6,'fixed pump examples not found')
    return stats,case

def summary(out):
    p=board_summary(lines(out/'reference_fp.jsonl'),lines(out/'inspection_gt.jsonl'))
    raw=lines(out/'channel_scores.jsonl')
    c,case=channel_summary(raw)
    return dict(pcb=p,channels=c,examples=case,recordings=len(raw)//3,models=3,
        forward_passes=8*len(raw),replayed_first=len(raw),max_original_diff=max(r['delta'] for r in raw))

def recompute(out):
    meta=read(out/'evidence.json')
    for name,digest in meta['files'].items():
        require(Path(name).name==name and sha(out/name)==digest,'changed '+name)
    result=summary(out)
    require(read(out/'summary.json')==result,'summary mismatch')
    for name,selected in [('D04','extended'),('D01','test')]:
        data,info=source(name,selected)
        require(meta[name]==info,'source changed '+name)
        if name=='D04':
            for r in lines(out/'channel_scores.jsonl'):
                a=data[r['variant']][r['case_id'].replace('D04_TEST_','D04_')]
                require(a['sha256']==r['input_sha256'] and a['prediction']['score']==r['original']
                        and a['ground_truth']['label']==r['label'] and a['baseline_member']==r['in_test']
                        and a['ground_truth']['condition']==r['condition'],'channel anchor mismatch')
        else:
            for v in VERSIONS:
                group=next(r for r in result['pcb'] if r['variant']==v and r['group']=='all')
                counts=[len(visible(r)) for r in data[v].values() if r['ground_truth']['label']=='normal']
                require(sum(counts)==group['fp_boxes'] and sum(x>0 for x in counts)==group['references_with_fp'],'reference FP count')
    print('PASS',result['forward_passes'],'channel predictions,',len(result['channels']),'strata',
          len(result['pcb']),'board summaries, max score delta',result['max_original_diff'],flush=True)

def main(out):
    out.mkdir(exist_ok=False,parents=True)
    git=revision();start=now()
    info=boards(out)
    snd=audio(out)
    result=summary(out)
    write_csv(out/'boards.csv',result['pcb'])
    write_csv(out/'channels.csv',result['channels'])
    dump(out/'tc14_tc15.json',result['examples'])
    dump(out/'summary.json',result)
    files={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    dump(out/'evidence.json',dict(git=git,started=start,ended=now(),D01=info,D04=snd,
         channels=list(range(8)),sample_rate=16000,files=files,script_sha256=sha(Path(__file__))))
    recompute(out)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=HOME/'reports/generated/paired_probes')
    ap.add_argument('--recompute',action='store_true')
    args=ap.parse_args()
    if args.recompute:recompute(args.out)
    else:main(args.out)
