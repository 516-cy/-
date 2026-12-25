
"""Train only on annotated crops and normal references in the development boards."""
from __future__ import annotations
import shutil
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image
import numpy as np
import onnx, onnxruntime as ort
import torch
from torch import nn
from src.training import development,begin,finish
from src.common import MODELS,raw_path,sha,read,hash_obj,now,dump,write_csv,write_lines,lines,revision
from src.vision.calibrate import validate_pcb
from src.vision.verifier import crop,scale,rescore
from src.inference import model,verify_model,defaults

class LocalNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        c=1
        for out in [16,32,48,64]:
            layers.extend([nn.Conv2d(c,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.SiLU(),
                       nn.Conv2d(out,out,3,padding=1,bias=False),nn.BatchNorm2d(out),nn.SiLU(),nn.MaxPool2d(2)])
            c=out
        self.features=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.2),nn.Linear(64*4*4,1))
    def forward(self,x):
        return self.head(self.features(x)).reshape(-1)

def proposals(rows,detector):
    targets=defaultdict(list)
    for r in rows:
        if r['split']!='train' or r['group_id']=='group77000':raise ValueError('not a training board')
        if r['boxes']:targets[r['pair_id']]=r['boxes']
    p=defaults('D01','control')
    x=[];y=[];source=[]
    for i,r in enumerate(rows,1):
        path=raw_path(r)
        if sha(path)!=r['sha256']:raise ValueError('input changed')
        positive=bool(r['boxes'])
        if positive!=(r['label']=='defect'):raise ValueError('ambiguous label')
        boxes=targets[r['pair_id']]
        with Image.open(path) as im:
            gray=im.convert('L')
        def append(b,kind):
            x.append(crop(gray,b['bbox']))
            y.append(int(positive))
            source.append(dict(index=len(x)-1,source=r['sample_id'],kind=kind,bbox=b['bbox'],defect=int(positive)))
        for b in boxes:append(b,'ground_truth' if positive else 'paired_reference')
        if not positive:
            proposed=detector.infer(path,p)[0]['boxes']
            for b in proposed[:4]:
                if b['confidence']>=.01:append(b,'hard_negative')
        if i%150==0:print(now(),'train board',i,len(rows),'crops',len(x),flush=True)
    return np.stack(x),np.array(y,np.float32),source

def main():
    tr,va=development('D01')
    parent=MODELS/'controls/D01'
    cfg=verify_model('D01','control')
    m=read(parent/'training.json')
    ids=read(parent/'training_inputs.json')
    lookup={r['sample_id']:r for r in tr}
    if len(ids['train'])!=len(tr) or set(ids['train'])!=set(lookup):raise ValueError('unexpected parent inputs')
    tr=[lookup[k] for k in ids['train']]
    if (hash_obj([r['sample_id'] for r in tr])!=m['train_signature'] or
            hash_obj([r['sample_id'] for r in va])!=m['val_signature']):raise ValueError('proposal source mismatch')
    if (MODELS/'pilot/D01/model.json').is_file():raise FileExistsError('model already registered')
    params=cfg['params']|dict(name='YOLO11n · 局部复判',verifier_epochs=20,verifier_batch=128,
              side=64,learning_rate=.001,combination='score*(0.05+0.95*p)^0.6')
    dest,meta=begin('D01',params,tr,va,'pilot')
    meta.update(model=params['name'],parent=cfg['model_version'],parent_train_git=cfg['train_git'])
    x,y,source=proposals(tr,model('D01','control'))
    write_lines(dest/'crop_sources.jsonl',source)
    counts=dict(Counter(i['kind'] for i in source))
    print('samples',counts,flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=LocalNet().to(device)
    images=torch.from_numpy(x).to(device)
    labels=torch.from_numpy(y).to(device)
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=(1-labels).sum()/labels.sum())
    opt=torch.optim.AdamW(net.parameters(),lr=params['learning_rate'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=params['verifier_epochs'])
    stats=[]
    for epoch in range(1,params['verifier_epochs']+1):
        net.train()
        losses=[]
        for idx in torch.randperm(len(x),device=device).split(params['verifier_batch']):
            data=images[idx,None].float()/127.5-1.
            data=torch.rot90(data,int(torch.randint(0,4,(1,)).item()),(-1,-2))
            if torch.rand(1).item()<.5:data=data.flip(-1)
            noise=torch.rand((len(idx),1,1,1),device=device)
            data=(data+.18*(noise-.5)).clamp(-1,1)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(data),labels[idx])
            loss.backward();opt.step()
            losses.append(loss.detach()*len(idx))
        scheduler.step()
        stats.append(dict(epoch=epoch,training_loss=float(sum(losses).item()/len(x))))
        write_csv(dest/'epochs.csv',stats)
        print(stats[-1],flush=True)
    torch.save(net.state_dict(),dest/'verifier.pth')
    verifier=nn.Sequential(net.cpu().eval(),nn.Sigmoid()).eval()
    example=torch.from_numpy(scale(x[:4]))
    path=dest/'verifier.onnx'
    torch.onnx.export(verifier,(example,),str(path),input_names=['input'],output_names=['probability'],
        dynamic_axes={'input':{0:'proposals'},'probability':{0:'proposals'}},opset_version=17,
        dynamo=False,do_constant_folding=True,external_data=False)
    onnx.checker.check_model(str(path))
    opts=ort.SessionOptions();opts.intra_op_num_threads=3
    session=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
    reference={r['sample_id']:r for r in lines(parent/'validation_predictions.jsonl')}
    if set(reference)!={r['sample_id'] for r in va}:raise ValueError('not all validation boards')
    checks=[];validation=[]
    for row in va:
        if row['group_id']!='group77000' or row['split']!='val':raise ValueError('unexpected validation source')
        path=raw_path(row)
        if sha(path)!=row['sha256']:raise ValueError('validation changed')
        rec=reference[row['sample_id']]
        if rec['ground_truth']['boxes']!=row['boxes']:raise ValueError('mismatched validation labels')
        boxes=rec['prediction']['boxes']
        if boxes and len(checks)<4:
            with Image.open(path) as im:gray=im.convert('L')
            batch=scale(np.stack([crop(gray,b['bbox']) for b in boxes[:16]]))
            with torch.inference_mode():a=verifier(torch.from_numpy(batch)).numpy()
            b=session.run(None,{'input':batch})[0]
            delta=float(np.abs(a-b).max())
            if delta>1e-4:raise ValueError('ONNX mismatch')
            checks.append(dict(sample_id=row['sample_id'],split='val',max_abs=delta,passed=True))
        rec['prediction']['boxes']=rescore(path,boxes,session)
        validation.append(rec)
    if len(checks)!=4:raise ValueError('too few validation parity checks')
    write_lines(dest/'validation_predictions.jsonl',validation)
    best,curve=validate_pcb(validation)
    write_csv(dest/'validation_curve.csv',curve)
    dump(dest/'calibration.json',dict(selected=best,board='group77000',n=len(va),rule='F0.5 with recall >= .85'))
    shutil.copyfile(parent/'infer.onnx',dest/'infer.onnx')
    if sha(dest/'infer.onnx')!=cfg['files']['infer.onnx']:raise ValueError('YOLO graph mismatch')
    files={k:sha(dest/k) for k in ['infer.onnx','verifier.onnx','calibration.json']}
    params['confidence']=best['confidence']
    finish(dest,meta,[dest/'verifier.pth',dest/'crop_sources.jsonl',dest/'calibration.json'],
          selection='fixed epoch 20 and F0.5 validation point',threshold=best['confidence'],crops=counts,
          parent_proposals_sha256=sha(parent/'validation_predictions.jsonl'))
    result=cfg|dict(variant='pilot',model_name=meta['model'],model_version='1.0.0-pilot+'+hash_obj(files)[:10],
        trained_at=meta['end'],params=params,files=files,train_git=meta['git'],export_git=revision(),exported_at=now(),
        parent_version=cfg['model_version'],verifier_parity=checks,verifier_input='N x 1 x 64 x 64')
    dump(dest/'model.json',result)
    print('registered',verify_model('D01','pilot')['model_version'],best,flush=True)

if __name__=='__main__':main()
