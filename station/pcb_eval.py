"""Freeze the verifier blend and operating point using only the board-disjoint validation split."""
from src.common import *
from src.inference import defaults,model
from src.vision.verifier import rescore
from src.evaluation.metrics import detection,match_one,prf
from station.pcb import small_ap

dest=HOME/'validation'
def raw(path):
    p,_=model('D01').infer(path,defaults('D01'))
    b=p['boxes']
    verify=rescore(path,b,model('D01','pilot').verifier)
    scores={(x['class'],tuple(x['bbox'])):x['confidence'] for x in verify}
    for x in b:x['verified']=scores.get((x['class'],tuple(x['bbox'])),0)
    return p

def blend(pred,weight,threshold):
    boxes=[dict(b,confidence=(1-weight)*b['confidence']+weight*b['verified']) for b in pred['boxes']]
    boxes.sort(key=lambda b:-b['confidence'])
    n=sum(b['confidence']>=threshold for b in boxes)
    return dict(pred,boxes=boxes,score=boxes[0]['confidence'] if boxes else 0.,detections=n,label='defect' if n else 'normal',threshold=threshold)

def load(split):
    out=[]
    for r in lines(HOME/f'datasets/D01_DeepPCB/splits/{split}.jsonl'):
        p=raw_path(r)
        assert sha(p)==r['sha256'] and r['split']==split
        out.append(dict(case_id=r['sample_id'],dataset_id='D01',sha256=r['sha256'],group=r['group_id'],ground_truth=dict(boxes=r['boxes'],label=r['label']),prediction=raw(p)))
    return out

def select(rows):
    candidates=[]
    for w in [0,.25,.5,.75,1]:
        mixed=[dict(r,prediction=blend(r['prediction'],w,0)) for r in rows]
        events=[e for r in mixed for e in match_one(r,True)[0]]
        total=sum(len(r['ground_truth']['boxes']) for r in rows)
        for t in [.08,.12,.16,.20,.25,.30,.35,.4,.45,.5]:
            hits=[e['status']=='tp' for e in events if e['confidence']>=t]
            tp=sum(hits)
            m=prf(tp,len(hits)-tp,total-tp)
            candidates.append(dict(weight=w,threshold=t,**m))
    floor=next(d['recall'] for d in candidates if d['weight']==0 and d['threshold']==.25)
    best=max((d for d in candidates if d['recall']>=floor),key=lambda d:d['f1'])
    write_csv(dest/'pcb-validation.csv',candidates)
    return {k:best[k] for k in ('weight','threshold')}

if __name__=='__main__':
    val=load('val')
    cfg=select(val)
    dump(HOME/'configs/pcb_frozen.json',cfg)
    print(cfg,flush=True)
    test=load('test')
    assert not {r['group'] for r in test}&{r['group'] for r in val}
    final=[dict(r,prediction=blend(r['prediction'],**cfg)) for r in test]
    write_lines(dest/'pcb-full.jsonl',final)
    result=dict(config=cfg,val=len(val),test=len(test),commit=revision(),time=now())
    for name,rows in [('baseline',test),('blend',final)]:
        result[name]=dict(detection(rows),small=small_ap(rows))
        print(name,[result[name][k] for k in ('map50','recall','f1')],flush=True)
    dump(dest/'pcb-full.json',result)
