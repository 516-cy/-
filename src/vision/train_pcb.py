"""Train six-class YOLO11n on the board-disjoint DeepPCB split."""
from pathlib import Path
import argparse,csv,json,os,shutil
import torch
from src.common import HOME,SEED,REGISTRY,ddir,raw_path,save_text,rank,sha
from src.training import CFG,begin,finish,development,pretrained
os.environ.setdefault('MPLCONFIGDIR',str(HOME/'cache'/'matplotlib'))
os.environ.setdefault('YOLO_CONFIG_DIR',str(HOME/'cache'/'ultralytics'))
os.environ.setdefault('YOLO_OFFLINE','true')
os.environ.setdefault('YOLO_AUTOINSTALL','false')
CLASSES=REGISTRY['D01']['labels']

def yolo_label(box,w,h):
    x,y,right,bottom=box['bbox']
    return f"{CLASSES.index(box['class'])} {(x+right)/(2*w):.8f} {(y+bottom)/(2*h):.8f} {(right-x)/w:.8f} {(bottom-y)/h:.8f}"

def stage(dest,rows,split):
    images=dest/'images'/split
    labels=dest/'labels'/split
    images.mkdir(parents=True,exist_ok=True)
    labels.mkdir(parents=True,exist_ok=True)
    files=[]
    for row in rows:
        path=raw_path(row)
        if sha(path)!=row['sha256']:raise ValueError(f"modified image {row['sample_id']}")
        out=images/(row['sample_id']+'.jpg')
        if not out.is_file(): shutil.copyfile(path,out)
        if sha(out)!=row['sha256']:raise ValueError('staged image is stale')
        text='\n'.join(yolo_label(box,row['width'],row['height']) for box in row['boxes'])
        (labels/(out.stem+'.txt')).write_text(text+'\n' if text else '',encoding='utf-8')
        files.append(out.resolve().as_posix())
    save_text(dest/(split+'.txt'),'\n'.join(files)+'\n')

def main(weights=None,control=False):
    from ultralytics import YOLO
    import ultralytics
    p=CFG['D01'].copy()
    tr,va=development('D01')
    # One template per four positive training images. Keep all held-out val templates.
    neg=sorted((r for r in tr if not r['boxes']),key=lambda r:rank(r['sample_id']))
    tr=[r for r in tr if r['boxes']]
    negative_count=len(neg) if control else len(tr)//4
    tr+=neg[:negative_count]
    dest,meta=begin('D01',p,tr,va,'control' if control else 'baseline')
    if control:meta['model']='YOLO11n · 全模板对照'
    meta['ultralytics']=ultralytics.__version__
    weight,meta['pretrained_sha256']=pretrained('D01',weights)
    data=ddir('D01')/'processed'/tr[0]['dataset_version']
    stage(data,tr,'train')
    stage(data,va,'val')
    config=data/'pcb.yaml'
    save_text(config,json.dumps(dict(path=data.resolve().as_posix(),train='train.txt',val='val.txt',names=CLASSES),indent=2))
    run=HOME/'cache'/'yolo'
    model=YOLO(str(weight))
    opts={k:v for k,v in p.items() if k not in ['name','weights','confidence','nms_iou','min_score','match_iou']}
    model.train(data=str(config),device=0 if torch.cuda.is_available() else 'cpu',workers=0,seed=SEED,
        deterministic=True,project=str(run),name='pcb_control' if control else 'pcb',exist_ok=True,cache=False,plots=False,
        amp='bf16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else False,
        verbose=False,**opts)
    source=Path(model.trainer.save_dir)
    shutil.copyfile(source/'weights'/'best.pt',dest/'best.pt')
    shutil.copyfile(source/'results.csv',dest/'epochs.csv')
    with (dest/'epochs.csv').open(encoding='utf-8') as f: history=list(csv.DictReader(f))
    finish(dest,meta,[dest/'best.pt'],epochs_completed=len(history),selection='Ultralytics validation fitness',
           validation_board='group77000',training_negative_templates=negative_count)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--control',action='store_true')
    args=ap.parse_args()
    main(args.weights,args.control)
