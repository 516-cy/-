"""Compact PatchCore baseline, per-category normal memory banks, no anomaly calibration."""
import argparse,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import wide_resnet50_2
from src.common import SEED,sha,dump,raw_path,write_csv
from src.training import CFG,begin,finish,development,pretrained
from src.vision.features import imagenet,rgb,smooth_patch_grid

class PatchBackbone(nn.Module):
    def __init__(self,weights):
        super().__init__()
        net=wide_resnet50_2(weights=None)
        net.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
        self.first=nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool,net.layer1,net.layer2)
        self.second=net.layer3

    @staticmethod
    def local(x,dim,side):
        y=F.avg_pool2d(x,3,stride=1,padding=1)
        return y.reshape(-1,dim,4,side,side).mean(dim=2)
    def forward(self,x):
        a=self.first(x)
        b=self.second(a)
        u=self.local(a,128,28)
        v=F.interpolate(self.local(b,256,14),size=(28,28),mode='bilinear',align_corners=False)
        u=F.normalize(u,p=2,dim=1)
        v=F.normalize(v,p=2,dim=1)
        return torch.cat([u,v],dim=1).permute(0,2,3,1).reshape(-1,784,384)

def get_rgb(row):
    path=raw_path(row)
    if sha(path)!=row['sha256']: raise ValueError('raw image hash mismatch')
    return rgb(path,224)

def extract(model,rows,device,batch):
    outputs=[]
    with ThreadPoolExecutor(4) as pool:
        it=pool.map(get_rgb,rows)
        for i in range(0,len(rows),batch):
            q=imagenet([next(it) for _ in range(min(batch,len(rows)-i))])
            outputs.append(model(torch.from_numpy(q).to(device)).cpu())
    return torch.cat(outputs,dim=0)

def coreset(memory,cfg,device):
    # Subsample candidates first. Use projected farthest-first traversal and keep
    # the original (unprojected) feature vectors for exact one-nearest-neighbor search.
    rng=torch.Generator().manual_seed(SEED)
    idx=torch.randperm(memory.shape[0],generator=rng)[:cfg['candidates']]
    x=memory[idx].to(device)
    proj=torch.randn((x.shape[1],cfg['projection']),generator=rng).to(device)
    projected=x@proj
    center=projected.mean(dim=0)
    nearest=torch.full((len(x),),float('inf'),device=device)
    chosen=[]
    for k in range(min(cfg['coreset'],len(x))):
        d=(projected-center).square().sum(dim=1)
        if k==0: j=d.argmax()
        else:
            nearest=torch.minimum(nearest,d)
            j=nearest.argmax()
        center=projected[j]
        chosen.append(j)
    return x[torch.stack(chosen)]

@torch.inference_mode()
def main(folder=None,isolated=False):
    cfg=CFG['D02'].copy()
    if isolated:cfg.update(name='PatchCore · 近邻隔离')
    tr,va=development('D02',isolated)
    if any(r['label']!='normal' for r in tr+va):raise ValueError('PatchCore accepts good samples only')
    dest,meta=begin('D02',cfg,tr,va,'pilot' if isolated else 'baseline')
    meta['model']=cfg['name']
    path,meta['pretrained_sha256']=pretrained('D02',folder)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=PatchBackbone(path).to(device).eval()
    arrays={}
    stats={}
    for cat in sorted({r['category'] for r in tr}):
        t0=time.perf_counter()
        training=[r for r in tr if r['category']==cat]
        validation=[r for r in va if r['category']==cat]
        feats=extract(model,training,device,cfg['batch'])
        bank=coreset(feats.reshape(-1,384),cfg,device)
        del feats
        v=extract(model,validation,device,cfg['batch'])
        grids=[]
        for f in v.split(8):
            dist=torch.cdist(f.to(device),bank).amin(-1)
            grids.extend(dist.cpu().numpy().reshape(-1,28,28))
        maps=np.stack([smooth_patch_grid(grid) for grid in grids])
        tau=float(np.quantile(maps.max(axis=(1,2)),cfg['image_quantile']))
        px=float(np.quantile(maps,cfg['pixel_quantile']))
        stats[cat]=dict(category=cat,train=len(training),val=len(validation),bank=len(bank),
            threshold=tau,pixel_threshold=px,seconds=round(time.perf_counter()-t0,3))
        arrays[cat]=bank.cpu().numpy()
        print(stats[cat],flush=True)
        write_csv(dest/'category_fit.csv',list(stats.values()))
    np.savez_compressed(dest/'banks.npz',**arrays)
    dump(dest/'calibration.json',stats)
    finish(dest,meta,[dest/'banks.npz',dest/'calibration.json'],
           selection='normal-only validation quantiles, separate image and pixel scales')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--weights',type=Path)
    ap.add_argument('--isolated',action='store_true')
    args=ap.parse_args()
    main(args.weights,args.isolated)
