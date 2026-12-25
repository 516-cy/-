
"""Pre-registered three-mixture control. Only development metadata and audio are opened."""
from __future__ import annotations
from collections import Counter
import numpy as np
import torch
from torch import nn
from src.common import ddir,lines,read,sha,write_csv,dump,MODELS
from src.training import begin,finish,seed_all,CFG
from src.audio.train import PumpCNN,load
from src.audio.control import augment
from src.audio.features import normalize
from src.evaluation.metrics import rank_metrics

MIX=['6 dB','0 dB','-6 dB']

def inputs():
    folder=ddir('D04')/'inventory_full/development'
    meta=read(folder/'quality.json')
    output=[]
    for tag,machines in [('train',{'id_00','id_02'}),('val',{'id_04'})]:
        path=folder/(tag+'.jsonl')
        if sha(path)!=meta['files'][tag]['sha256']:raise ValueError('changed split '+tag)
        rows=lines(path)
        if {r['unit'] for r in rows}!=machines or any(r['split']!=tag or r['dataset_version']!=meta['version']
                or r['dataset_id']!='D04' or r['group_id']!=r['unit'] for r in rows):
            raise ValueError('wrong source data')
        counts=Counter(r['recording_key'] for r in rows)
        if set(counts.values())!={3}:raise ValueError('incomplete mixes')
        output.append(rows)
    if {i['sha256'] for i in output[0]} & {i['sha256'] for i in output[1]}:raise ValueError('duplicate audio')
    return output

def select(y,score,conditions):
    score=np.asarray(score,dtype=np.float64)
    y=np.asarray(y,dtype=bool);conditions=np.asarray(conditions)
    if y.shape!=score.shape or y.shape!=conditions.shape or set(conditions)!=set(MIX) or not np.isfinite(score).all():
        raise ValueError('invalid scores')
    vals=np.unique(score)
    th=np.unique(np.r_[0.,.5,1.,(vals[1:]+vals[:-1])/2.])
    rates=[];aucs=[]
    for k in MIX:
        sl=conditions==k
        positive=np.sort(score[sl&y]);negative=np.sort(score[sl&~y])
        if min(len(positive),len(negative))==0:raise ValueError('each mix needs both classes')
        p=1.-np.searchsorted(positive,th,side='left')/len(positive)
        n=np.searchsorted(negative,th,side='left')/len(negative)
        rates.append([p,n])
        aucs.append(rank_metrics(y[sl],score[sl])['auroc'])
    r=np.asarray(rates)
    ba=r.mean(1)
    pick=np.lexsort((np.abs(th-.5),-r.min((0,1)),-ba.mean(0),-ba.min(0)))[0]
    return dict(threshold=float(th[pick]),min_auc=float(min(aucs)),mean_auc=float(np.mean(aucs)),
          min_bacc=float(ba[:,pick].min()),mean_bacc=float(ba[:,pick].mean()),
          worst_class_recall=float(r[:,:,pick].min()),auc_plus6=aucs[0],auc_zero=aucs[1],auc_minus6=aucs[2])

def sample_weights(rows):
    keys=[r['unit']+'/'+r['label'] for r in rows]
    counts=Counter(keys)
    if len(counts)!=4:raise ValueError('both classes required in each training unit')
    return np.asarray([len(keys)/(len(counts)*counts[k]) for k in keys],np.float32)

def main():
    tr,va=inputs()
    cfg=CFG['D04']|dict(name='Log-Mel CNN · 多噪声训练',epochs=25,
          alternatives=['center','cmvn','delta'],time_roll=True,mask_frequency_bands=4,
          loss='equal weight per training machine and class',selection='docs/reviews/pilot_plan.md')
    if (MODELS/'pilot/D04/training.json').exists():raise FileExistsError('pilot training already frozen')
    dest,meta=begin('D04',cfg,tr,va,'pilot')
    meta['model']=cfg['name']
    print('development',len(tr),len(va),flush=True)
    tx,ty=load(tr);vx,vy=load(va)
    machine=[r['condition'] for r in va]
    device='cuda' if torch.cuda.is_available() else 'cpu'
    labels=torch.from_numpy(ty).to(device)
    weights=torch.from_numpy(sample_weights(tr)).to(device)
    loss_fn=nn.BCEWithLogitsLoss(reduction='none')
    history=[];best=(-1,-1,-1)
    for transform in cfg['alternatives']:
        seed_all()
        desc=dict(transform=transform)
        # Keep corpus tensors on the host and stream small minibatches to the accelerator.
        x=torch.from_numpy(normalize(tx,desc)[:,None])
        val=torch.from_numpy(normalize(vx,desc)[:,None])
        net=PumpCNN().to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=1e-4)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'])
        for ep in range(1,cfg['epochs']+1):
            net.train();total=0.
            for i in torch.randperm(len(tr)).split(cfg['batch']):
                opt.zero_grad(set_to_none=True)
                idx=i.to(device)
                logits=net(augment(x[i].to(device)))
                loss=(loss_fn(logits,labels[idx])*weights[idx]).mean()
                loss.backward();opt.step()
                total+=loss.detach()*len(i)
            sched.step()
            net.eval()
            with torch.inference_mode():
                score=torch.cat([net(b.to(device)).sigmoid() for b in val.split(cfg['batch'])]).cpu().numpy()
            entry=dict(transform=transform,epoch=ep,loss=float(total.item()/len(tr)),**select(vy,score,machine))
            history.append(entry)
            print(entry,flush=True)
            order=(entry['min_auc'],entry['mean_auc'],entry['min_bacc'])
            if order>best:
                best=order;selected=entry
                torch.save(net.state_dict(),dest/'best.pth')
                write_csv(dest/'validation.csv',[dict(sample_id=r['sample_id'],condition=r['condition'],
                           label=r['label'],score=float(v)) for r,v in zip(va,score)])
            write_csv(dest/'epochs.csv',history)
        del x,val
    dump(dest/'calibration.json',dict(transform=selected['transform'],threshold=selected['threshold'],
        from_unit='id_04',conditions=MIX,selection=selected))
    print('selected',selected,flush=True)
    finish(dest,meta,[dest/'best.pth',dest/'calibration.json'],best_epoch=selected['epoch'],
           selection=cfg['selection'],transform=selected['transform'],threshold=selected['threshold'],
           validation_auc=selected['mean_auc'],validation_min_auc=selected['min_auc'])

if __name__=='__main__':main()
