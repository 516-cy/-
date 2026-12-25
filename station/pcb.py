"""Four fixed orientations. No threshold fitting or use of labels at inference."""
from collections import Counter,defaultdict
from PIL import Image
import numpy as np
from src.common import HOME,lines,write_lines,dump,sha,revision,now
from src.inference import model,defaults
from src.vision.features import rgb
from src.vision.yolo import postprocess
from src.evaluation.metrics import detection,average_precision,match_one,rectangles_iou

def infer(path):
    net=model('D01')
    params=defaults('D01')
    with Image.open(path) as im:w,h=im.size
    x=rgb(path,640).transpose(2,0,1)[None]/np.float32(255)
    views=[]
    for dy,dx in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        y=net.run(x[:,:,::dy,::dx])
        if dx<0:y[:,0]=640-y[:,0]
        if dy<0:y[:,1]=640-y[:,1]
        views.append(y)
    # Suppress duplicate boxes after inverse projection in a shared coordinate system.
    raw=np.concatenate(views,axis=2)
    boxes=postprocess(raw,w,h,params['nms_iou'],params['min_score'])
    n=sum(b['confidence']>=params['confidence'] for b in boxes)
    return dict(label='defect' if n else 'normal',score=boxes[0]['confidence'] if boxes else 0.,
        boxes=boxes,detections=n,width=w,height=h,threshold=params['confidence'])

def small_ap(rows):
    # Match against all labels. Ignore hits on large objects and unmatched large boxes.
    area=lambda b:(b[2]-b[0])*(b[3]-b[1])
    counts=Counter()
    events=defaultdict(list)
    for r in rows:
        gt=r['ground_truth']['boxes']
        counts.update(b['class'] for b in gt if area(b['bbox'])<1024)
        for e in match_one(r,True)[0]:
            j=e['matched_gt']
            b=gt[j] if j is not None else r['prediction']['boxes'][e['pred_index']]
            if area(b['bbox'])<1024:events[e['class']].append((e['confidence'],int(j is not None)))
    ap={k:average_precision(events[k],n) for k,n in counts.items()}
    return dict(map50=float(np.mean(list(ap.values()))),classes=ap,counts=dict(counts))

if __name__=='__main__':
    dest=HOME/'validation'
    base=lines(dest/'D01-baseline/predictions.jsonl')
    tta=[]
    for r in base:
        path=HOME/r['input_path']
        assert sha(path)==r['sha256']
        tta.append(dict(case_id=r['case_id'],dataset_id='D01',ground_truth=r['ground_truth'],
            input_path=r['input_path'],sha256=r['sha256'],prediction=infer(path)))
    write_lines(dest/'pcb-tta.jsonl',tta)
    groups=dict(baseline=base,pilot=lines(dest/'D01-pilot/predictions.jsonl'),tta=tta)
    scores={k:dict(detection(rows),small=small_ap(rows)) for k,rows in groups.items()}
    dump(dest/'pcb-tta.json',dict(scores=scores,model=model('D01').meta,params=defaults('D01'),time=now(),commit=revision()))
    print([(k,v['map50'],v['recall'],v['f1'],v['small']['map50'],v['by_size']['small']) for k,v in scores.items()])
