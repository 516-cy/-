"""A separately registered validation-selected control, never overwriting the original CNN."""
import numpy as np
import torch
from torch import nn
from src.audio.train import load,PumpCNN
from src.audio.features import normalize
from src.training import begin,development,finish,CFG,seed_all
from src.common import dump,write_csv,sha,now

def select_operating_point(y,s):
    positive=s[y==1];negative=s[y==0]
    if not len(positive) or not len(negative):raise ValueError('binary validation needed')
    auc=float((positive[:,None]>negative).mean()+.5*(positive[:,None]==negative).mean())
    u=np.unique(s.astype(np.float64))
    if len(u)==1:return auc,.5,.5,0.
    thresholds=(u[1:]+u[:-1])/2
    tpr=(positive[:,None]>=thresholds).mean(0)
    tnr=(negative[:,None]<thresholds).mean(0)
    balanced=(tpr+tnr)/2
    worst=np.minimum(tpr,tnr)
    feasible=worst>=.25
    priority=np.where(feasible,balanced,0)
    j=np.lexsort((np.abs(thresholds-.5),-worst,-priority))[0]
    return auc,float(thresholds[j]),float(balanced[j]),float(worst[j])

def augment(x):
    offset=int(torch.randint(0,x.shape[-1],(1,)).item())
    x=x.roll(offset,dims=-1)
    start=int(torch.randint(0,x.shape[-2]-4,(1,)).item())
    x[:,:,start:start+4,:]=0
    return x

def main():
    tr,va=development('D04')
    assert {r['unit'] for r in tr}=={'id_00','id_02'} and {r['unit'] for r in va}=={'id_04'}
    cfg=CFG['D04'] | dict(name='Log-Mel CNN · 归一化对照',epochs=20,
        alternatives=['center','cmvn','contrast','delta'],time_roll=True,freq_mask_width=4)
    dest,meta=begin('D04',cfg,tr,va,'control')
    meta['model']=cfg['name']
    tx,ty=load(tr)
    vx,vy=load(va)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    y=torch.from_numpy(ty).to(device)
    history=[]
    best=(-1.,-1.)
    for name in cfg['alternatives']:
        seed_all()
        stats={'transform':name}
        x=torch.from_numpy(normalize(tx,stats)[:,None]).to(device)
        val=torch.from_numpy(normalize(vx,stats)[:,None]).to(device)
        net=PumpCNN().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
        loss_fn=nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
        for epoch in range(1,cfg['epochs']+1):
            net.train()
            total=0
            for idx in torch.randperm(len(tr),device=device).split(cfg['batch']):
                opt.zero_grad(set_to_none=True)
                loss=loss_fn(net(augment(x[idx])),y[idx])
                loss.backward()
                opt.step()
                total+=loss.item()*len(idx)
            schedule.step()
            with torch.inference_mode():
                net.eval()
                scores=torch.cat([net(b).sigmoid() for b in val.split(cfg['batch'])]).cpu().numpy()
            auc,tau,bacc,worst=select_operating_point(vy,scores)
            item=dict(transform=name,epoch=epoch,loss=total/len(tr),val_auc=auc,
                      val_balanced_accuracy=bacc,threshold=tau,min_recall=worst)
            history.append(item)
            print(item,flush=True)
            if (auc,bacc)>best:
                best=(auc,bacc)
                selected=item
                torch.save(net.state_dict(),dest/'best.pth')
                write_csv(dest/'validation.csv',[dict(sample_id=r['sample_id'],label=r['label'],score=float(s)) for r,s in zip(va,scores)])
        write_csv(dest/'epochs.csv',history)
    dump(dest/'calibration.json',dict(transform=selected['transform'],threshold=selected['threshold'],from_unit='id_04'))
    print('selected',selected,flush=True)
    finish(dest,meta,[dest/'best.pth',dest/'calibration.json'],best_epoch=selected['epoch'],
        selection='id_04 AUROC, balanced accuracy, first observed',validation_auc=best[0],
        threshold=selected['threshold'],transform=selected['transform'])

if __name__=='__main__':main()
