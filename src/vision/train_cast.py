"""Image-level OK / NG. Only train and validation splits are opened."""
import argparse,copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18
from src.common import raw_path,sha,write_csv
from src.training import CFG,begin,finish,development,pretrained
from src.vision.features import rgb,imagenet

def load(rows,size):
    def one(r):
        path=raw_path(r)
        if sha(path)!=r['sha256']: raise ValueError('raw hash mismatch')
        return rgb(path,size)
    pixels=np.empty((len(rows),size,size,3),np.uint8)
    with ThreadPoolExecutor(6) as pool:
        for i,a in enumerate(pool.map(one,rows)): pixels[i]=a
    labels=torch.tensor([int(r['label']=='NG') for r in rows],dtype=torch.long)
    return pixels,labels

def main(folder=None,frozen=False,isolated=False):
    cfg=CFG['D03'].copy()
    if frozen:
        cfg.update(freeze_backbone=True,epochs=12,lr=.003,name='ResNet18 · 线性探针')
    if isolated and frozen:raise ValueError('select only one variant')
    if isolated:cfg.update(name='ResNet18 · 近邻隔离')
    tr,va=development('D03',isolated)
    if any(r['published']!='train' for r in tr+va):raise ValueError('unexpected original split')
    dest,meta=begin('D03',cfg,tr,va,'pilot' if isolated else 'control' if frozen else 'baseline')
    meta['model']=cfg['name']
    path,meta['pretrained_sha256']=pretrained('D03',folder)
    net=resnet18(weights=None)
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    if frozen:
        for par in net.parameters():par.requires_grad_(False)
    net.fc=nn.Linear(net.fc.in_features,2)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=net.to(device)
    tx,ty=load(tr,cfg['size'])
    vx,vy=load(va,cfg['size'])
    batch=cfg['batch']
    if frozen:
        backbone=nn.Sequential(*list(net.children())[:-1],nn.Flatten()).eval()
        @torch.no_grad()
        def cache_features(a):
            return torch.cat([backbone(torch.from_numpy(imagenet(a[i:i+batch])).to(device)).cpu() for i in range(0,len(a),batch)])
        tx,vx=cache_features(tx),cache_features(vx)
        model=net.fc
    else:model=net
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.0001)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    loss_fn=nn.CrossEntropyLoss()
    history=[]
    best_loss=float('inf')
    for epoch in range(cfg['epochs']):
        model.train()
        train_loss=0.
        for idx in torch.randperm(len(tr)).split(batch):
            x=tx[idx].to(device) if frozen else torch.from_numpy(imagenet(tx[idx.numpy()])).to(device)
            y=ty[idx].to(device)
            if not frozen and torch.rand(1).item()<.5:x=x.flip(-1)
            if not frozen and torch.rand(1).item()<.5:x=x.flip(-2)
            opt.zero_grad(set_to_none=True)
            logits=model(x)
            loss=loss_fn(logits,y)
            loss.backward()
            opt.step()
            train_loss+=loss.item()*len(idx)
        net.eval()
        with torch.inference_mode():
            logits=torch.cat([model(vx[i:i+batch].to(device) if frozen else torch.from_numpy(imagenet(vx[i:i+batch])).to(device)).cpu()
                              for i in range(0,len(va),batch)])
            val_loss=loss_fn(logits,vy).item()
            accuracy=(logits.argmax(1)==vy).float().mean().item()
        history.append(dict(epoch=epoch+1,lr=opt.param_groups[0]['lr'],loss=train_loss/len(tr),
                            val_loss=val_loss,val_accuracy=accuracy))
        print(history[-1],flush=True)
        write_csv(dest/'epochs.csv',history)
        if val_loss<best_loss:
            best_loss=val_loss
            best_epoch=epoch+1
            torch.save(net.state_dict(),dest/'best.pth')
        scheduler.step()
    finish(dest,meta,[dest/'best.pth'],best_epoch=best_epoch,selection='lowest validation cross entropy')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path)
    variants=ap.add_mutually_exclusive_group()
    variants.add_argument('--frozen',action='store_true')
    variants.add_argument('--isolated',action='store_true')
    args=ap.parse_args()
    main(args.weights,args.frozen,args.isolated)
