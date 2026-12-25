"""Paired replay on immutable candidate inputs. No training or threshold search."""
from src.common import HOME, GOLD, lines, write_lines, dump, now, revision, sha, write_csv
from src.inference import model,defaults
from src.vision.features import read_mask
from src.evaluation.metrics import evaluate,per_case
import numpy as np
import sys

out=HOME/'validation'
def replay(ds,variant,folder):
    folder.mkdir(parents=True,exist_ok=True)
    net=model(ds,variant)
    params=defaults(ds,variant)
    rows=[]
    for r in lines(GOLD/'manifest.jsonl'):
        if r['dataset_id']!=ds:continue
        path=HOME/r['input_path']
        assert sha(path)==r['sha256'] and r['split']=='test'
        gt=r['ground_truth']
        p,art=net.infer(path,params,gt.get('category'))
        mask=None
        if ds=='D02':
            mask=read_mask(HOME/gt['mask_path'] if gt.get('mask_path') else None)
            f=folder/(r['case_id']+'.npz')
            np.savez_compressed(f,heat=art['heat'],mask=mask)
            r['artifacts']=dict(maps=f.name,maps_sha256=sha(f))
        r.update(prediction=p,model_version=net.meta['model_version'],params=params)
        r['assessment']=per_case(ds,r,art.get('heat'),mask,params.get('localization_iou',.1))
        rows.append(r)
    write_lines(folder/'predictions.jsonl',rows)
    dump(folder/'run.json',dict(id=folder.name,commit=revision(),time=now(),model=net.meta,scope='v1.0-rc1',work_order='03-1' if ds<'D04' else '03-2'))

if __name__=='__main__':
    result={}
    errors=[]
    for ds in ['D01','D02','D03','D04','D05']:
        for v in (['baseline','pilot','control'] if ds=='D02' else ['baseline','pilot']):
            folder=out/(ds+'-'+v)
            print(folder.name,now(),flush=True)
            if '--metrics' not in sys.argv:replay(ds,v,folder)
            rows=lines(folder/'predictions.jsonl')
            ids=[r['case_id'] for r in rows]
            if v=='baseline':scope=ids
            assert scope==ids
            result[folder.name]=evaluate(ds,rows,folder)
            for r in rows:
                if r['assessment']['problems']:
                    errors.append(dict(run=folder.name,case=r['case_id'],truth=r['ground_truth']['label'],label=r['prediction']['label'],score=r['prediction']['score'],issues=' / '.join(r['assessment']['problems']),path=r['input_path']))
            dump(out/'metrics.json',result)
    write_csv(out/'errors.csv',errors)

