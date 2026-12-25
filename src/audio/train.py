"""Supervised binary CNN. No sample from held-out machines or DUE is used for fitting."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from src.audio.wav import read_first
from src.audio.features import normalize,logmel
from src.common import raw_path,sha,write_csv,dump
from src.training import CFG,begin,finish,development

class PumpCNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers=[]
        c=1
        for out,k in [(16,(2,4)),(32,(2,4)),(48,(2,2)),(64,(2,2))]:
            layers.extend([nn.Conv2d(c,out,3,padding=1,bias=False),nn.BatchNorm2d(out),
                           nn.ReLU(inplace=True),nn.MaxPool2d(k)])
            c=out
        self.main=nn.Sequential(*layers)
        self.head=nn.Sequential(nn.Flatten(),nn.Dropout(.3),nn.Linear(64*4,1))

    def forward(self,x):
        # Keep four coarse frequency regions, pool only over time.
        return self.head(self.main(x).mean(dim=3)).flatten()

def load(rows):
    def one(r):
        p=raw_path(r)
        if sha(p)!=r['sha256']: raise ValueError(f"input changed: {r['sample_id']}")
        return logmel(read_first(p))
    with ThreadPoolExecutor(4) as pool:
        x=np.stack(list(pool.map(one,rows)))
    return x,np.array([r['label']=='abnormal' for r in rows],np.float32)

def val_statistics(y,s):
    pos=s[y==1]
    neg=s[y==0]
    if len(pos)==0 or len(neg)==0:raise ValueError('validation needs both classes')
    auc=float(((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()))
    u=np.unique(s)
    c=np.unique(np.r_[.5,(u[1:]+u[:-1])/2])
    # Youden J on id_04 only. Choose the threshold closest to 0.5 for ties.
    j=(pos[:,None]>=c).mean(0)-(neg[:,None]>=c).mean(0)
    idx=np.lexsort((np.abs(c-.5),-j))[0]
    return auc,float(c[idx]),float((j[idx]+1)/2)

def main():
    cfg=CFG['D04']
    tr,va=development('D04')
    if {r['unit'] for r in tr}!={'id_00','id_02'} or {r['unit'] for r in va}!={'id_04'}:
        raise ValueError('expected train id_00 / id_02, validation id_04')
    dest,meta=begin('D04',cfg,tr,va)
    tx,ty=load(tr)
    vx,vy=load(va)
    stats={'mean':tx.mean((0,2),dtype=np.float64).tolist(),'std':tx.std((0,2),dtype=np.float64).tolist()}
    device='cuda' if torch.cuda.is_available() else 'cpu'
    def tensor(x):return torch.from_numpy(normalize(x,stats)[:,None]).to(device)
    x=tensor(tx)
    vx=tensor(vx)
    y=torch.from_numpy(ty).to(device)
    net=PumpCNN().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
    loss_fn=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    best=(-1,-1)
    history=[]
    for epoch in range(1,cfg['epochs']+1):
        net.train()
        total=0
        for idx in torch.randperm(len(tr),device=device).split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(net(x[idx]),y[idx])
            loss.backward()
            opt.step()
            total+=loss.item()*len(idx)
        schedule.step()
        with torch.inference_mode():
            net.eval()
            scores=torch.cat([net(b).sigmoid() for b in vx.split(cfg['batch'])]).cpu().numpy()
        auc,tau,bacc=val_statistics(vy,scores)
        history.append(dict(epoch=epoch,loss=total/len(tr),val_auc=auc,val_balanced_accuracy=bacc,threshold=tau))
        print(history[-1],flush=True)
        write_csv(dest/'epochs.csv',history)
        if (auc,bacc)>best:
            best=(auc,bacc)
            best_epoch=epoch
            best_tau=tau
            torch.save(net.state_dict(),dest/'best.pth')
            write_csv(dest/'validation.csv',[dict(sample_id=r['sample_id'],label=r['label'],score=float(s)) for r,s in zip(va,scores)])
    dump(dest/'calibration.json',dict(**stats,threshold=best_tau,from_unit='id_04'))
    finish(dest,meta,[dest/'best.pth',dest/'calibration.json'],best_epoch=best_epoch,
           selection='validation AUROC then balanced accuracy; per-band training moments, validation Youden J',
           validation_auc=best[0],threshold=best_tau)

if __name__=='__main__': main()
