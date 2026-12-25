"""Independent compact CNN. Run with the training Python and QC_DATA pointing to the raw data root."""
import numpy as np
import torch
from torch import nn
from src.common import *
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from src.evaluation.metrics import binary
torch.manual_seed(20261225)
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'
out=HOME/'validation'
def batch(split):
    rows=lines(HOME/'datasets/D03_Casting/splits'/(split+'.jsonl'))
    def load(r):
        path=raw_path(r)
        assert sha(path)==r['sha256'] and r['split']==split
        with Image.open(path) as im:return np.asarray(im.convert('L').resize((128,128)))
    with ThreadPoolExecutor(5) as pool:
        x=torch.tensor(np.stack(list(pool.map(load,rows))),device=device)[:,None].float()/127.5-1
    return x,torch.tensor([int(r['label']=='NG') for r in rows],device=device),rows

def build():
    layers=[]
    for a,b in [(1,16),(16,32),(32,64),(64,96)]:
        layers.extend([nn.Conv2d(a,b,3,padding=1,bias=False),nn.BatchNorm2d(b),nn.ReLU(),nn.MaxPool2d(2)])
    return nn.Sequential(*layers,nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Dropout(.2),nn.Linear(864,2)).to(device)
@torch.no_grad()
def evaluate(net,x,y):
    net.eval()
    logits=torch.cat([net(v) for v in x.split(96)])
    return nn.functional.cross_entropy(logits,y).item(),logits.softmax(1)[:,1].cpu().tolist()
if __name__=='__main__':
    print(device,flush=True)
    tx,ty,tr=batch('train')
    vx,vy,va=batch('val')
    assert not {r['sha256'] for r in tr}&{r['sha256'] for r in va}
    net=build()
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12)
    loss=nn.CrossEntropyLoss(weight=1/ty.bincount().float())
    best=float('inf')
    history=[]
    path=MODELS/'casting-compact.pt'
    for epoch in range(12):
        net.train()
        for ids in torch.randperm(len(ty),device=device).split(96):
            x=tx[ids]
            if torch.rand(1).item()<.5:x=x.flip(3)
            x=x.rot90(int(torch.randint(4,(1,))),[2,3])
            x=x*(.9+.2*torch.rand(len(x),1,1,1,device=device))
            opt.zero_grad()
            l=loss(net(x),ty[ids])
            l.backward()
            opt.step()
        sched.step()
        val,_=evaluate(net,vx,vy)
        history.append(dict(epoch=epoch+1,loss=val))
        if val<best:
            torch.save(net.state_dict(),path)
            best=val
        print(epoch+1,val,flush=True)
    net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    x,y,te=batch('test')
    assert not {r['sha256'] for r in tr+va}&{r['sha256'] for r in te}
    _,scores=evaluate(net,x,y)
    rows=[dict(case_id=r['sample_id'],sha256=r['sha256'],ground_truth=dict(label=r['label']),prediction=dict(label='NG' if s>=.5 else 'OK',score=s)) for r,s in zip(te,scores)]
    write_lines(out/'casting-compact.jsonl',rows)
    summary=dict(model='CompactCNN-4',device=device,seed=20261225,counts=[len(tr),len(va),len(te)],epochs=history,sha=sha(path),time=now(),metrics=binary(rows,'NG'))
    dump(out/'casting-compact.json',summary)
    print(summary['metrics'])
